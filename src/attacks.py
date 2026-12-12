import matplotlib.pyplot as plt
import torch
from torchmetrics.image import StructuralSimilarityIndexMeasure

def run_taxonomy_attack(all_x, all_y, rank_ids, rank_name, classifier, encoder, device, batch_size=32, steps=100, c=1.0):
    """Rank-level CW. """
    chunks = []

    for start in range(0, len(all_x), batch_size):
        x = all_x[start:start + batch_size]
        y = all_y[start:start + batch_size]

        allowed = rank_ids[None, :] != rank_ids[y][:, None]

        noise = torch.zeros_like(x, requires_grad=True)
        optimizer = torch.optim.Adam([noise], lr=0.01)

        best_size = torch.full((len(x),), float("inf"), device=device)
        best_attack = x.clone()

        for step in range(steps):
            attacked = (x + noise).clamp(0, 1)
            scores = classifier(encoder(attacked))

            best_same = scores.masked_fill(allowed, -1e9).max(dim=1).values
            best_other = scores.masked_fill(~allowed, -1e9).max(dim=1).values

            margin = best_same - best_other
            size = (attacked - x).flatten(1).square().sum(dim=1)

            loss = (size + c * margin.clamp(min=0)).sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            better = (margin < 0) & (size < best_size)
            best_size[better] = size[better].detach()
            best_attack[better] = attacked[better].detach()

        chunks.append(best_attack.detach())
        print(f"{rank_name}: done {min(start + len(x), len(all_x))}/{len(all_x)}")

    final = (torch.cat(chunks) * 255).round() / 255

    with torch.no_grad():
        pred = classifier(encoder(final)).argmax(dim=1)

    fooled = rank_ids[pred] != rank_ids[all_y]

    success = fooled.sum().item()
    total = len(all_y)

    median_l2 = ((final - all_x).flatten(1).norm(dim=1)[fooled].median().item() if success else float("nan"))
    median_ssim = calculate_ssim(final, all_x, device, fooled)

    print(f"\n{rank_name} attack:")
    print(f"Success: {success}/{total} ({100 * success / total:.1f}%)")
    print(f"Median L2: {median_l2:.4f}")
    print(f"Median SSIM: {median_ssim:.4f}")

    return {
        "final": final,
        "pred": pred,
        "fooled": fooled,
        "success": success,
        "median_l2": median_l2,
        "median_ssim": median_ssim
    }

def calculate_ssim(final, original, device, fooled, batch_size=64):
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0, reduction="none").to(device)

    with torch.no_grad():
        values = torch.cat([
            ssim(final[i:i + batch_size], original[i:i + batch_size])
            for i in range(0, len(original), batch_size)
        ])

    return values[fooled].median().item() if fooled.any() else float("nan")

def run_taxonomic_pgd(x, y, rank_ids, eps_255, classifier, encoder, steps=20):
    """Rank-level PGD under an L-inf budget of eps_255/255."""
    eps = eps_255 / 255
    alpha = eps / 4
    allowed = rank_ids[None, :] != rank_ids[y][:, None]   # True = different rank from true
    delta = torch.zeros_like(x, requires_grad=True)

    for _ in range(steps):
        attacked = (x + delta).clamp(0, 1)
        scores = classifier(encoder(attacked))
        best_same = scores.masked_fill(allowed, -1e9).max(dim=1).values
        best_other = scores.masked_fill(~allowed, -1e9).max(dim=1).values
        loss = (best_other - best_same).sum()

        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta += alpha * grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(0, 1) - x)

    return (((x + delta).detach().clamp(0, 1)) * 255).round() / 255
    
def pgd_attack(x, y, classifier, encoder, eps, steps=50, rel_step=0.25):
    """ PGD: how often does the attack succeed if no pixel may change by more than eps/255?"""
    # Set a perturbation budget
    alpha = rel_step * eps
    delta = ((x + (torch.rand_like(x) * 2 - 1) * eps).clamp(0, 1) - x).requires_grad_(True)

    # Iteratively try to fool the classifier
    for _ in range(steps):
        scores = classifier(encoder(x + delta))
        true_score = scores.gather(1, y[:, None])[:, 0]
        others = scores.clone()
        others.scatter_(1, y[:, None], -1e9)
        margin = true_score - others.max(dim=1).values          # < 0 means fooled

        grad, = torch.autograd.grad(margin.sum(), delta)

        with torch.no_grad():
            # Update the perturbation
            delta -= alpha * grad.sign()
            # Project the perturbation back into the allowed range
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(0, 1) - x)

    return ((x + delta).detach() * 255).round() / 255          # what a saved PNG can hold


def evaluate_pgd(all_x, all_y, pgd_imgs, classifier, encoder):
    rows = []
    for eps_255, adv_all in pgd_imgs.items():
        # Move images to the same device as the original images
        adv_all = adv_all.to(all_x.device)
        fooled_all, l2_all = [], []

        for start in range(0, len(all_x), 32):
            x = all_x[start:start + 32]
            y = all_y[start:start + 32]
            adv = adv_all[start:start + 32]
            with torch.no_grad():
                fooled_all.append(
                    classifier(encoder(adv)).argmax(dim=1) != y
                )

            l2_all.append((adv - x).flatten(1).norm(dim=1))

        fooled = torch.cat(fooled_all)
        l2 = torch.cat(l2_all)
        median_ssim = calculate_ssim(adv_all, all_x, all_x.device, fooled)
        success = fooled.sum().item()
        total = len(all_y)

        rows.append({
            "max pixel change (/255)": eps_255,
            "success rate": success / total,
            "median L2": l2[fooled].median().item() if success else float("nan"),
            "median SSIM": median_ssim
        })

        print(rows[-1])
    return rows

# Black-box transfer
def evaluate_transfer(imgs, clean_imgs, labels, classifier, encoder, device, rank_ids=None, batch_size=64):
    predictions = []
    with torch.no_grad():
        for start in range(0, len(imgs), batch_size):
            x = imgs[start:start + batch_size].to(device)
            predictions.append(classifier(encoder(x)).argmax(dim=1).cpu())

    pred = torch.cat(predictions)
    labels = labels.cpu()

    fooled = pred != labels if rank_ids is None else rank_ids.cpu()[pred] != rank_ids.cpu()[labels]
    success = fooled.sum().item()
    total = len(labels)

    l2 = (imgs.cpu() - clean_imgs.cpu()).flatten(1).norm(dim=1)
    median_l2 = l2[fooled].median().item() if success else float("nan")
    median_ssim = calculate_ssim(imgs.to(device), clean_imgs.to(device), device, fooled.to(device), batch_size)

    return {
        "pred": pred,
        "fooled": fooled,
        "success": success,
        "rate": success / total,
        "median_l2": median_l2,
        "median_ssim": median_ssim
    }

# Helper function: show an example of a clean image vs the attack image
def show_attack_example(final, pred, fooled, x, y, attack_name, classes, species_names, example=0):
    indices = torch.where(fooled)[0]
    i = indices[example].item()
    noise_i = final[i] - x[i]
    
    true_id, pred_id = classes[int(y[i])], classes[int(pred[i])]
    true_name, pred_name = species_names.get(str(true_id), str(true_id)), species_names.get(str(pred_id), str(pred_id))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(x[i].permute(1, 2, 0).cpu())
    axes[0].set_title(f"Original: {true_name}")
    axes[1].imshow(final[i].permute(1, 2, 0).cpu())
    axes[1].set_title(f"Attacked: {pred_name}")
    axes[2].imshow((noise_i * 20 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu())
    axes[2].set_title("Noise x20")
    for ax in axes:
        ax.axis("off")

    plt.suptitle(f"{attack_name} – perceptibility")
    plt.tight_layout()
    plt.show()

    print("Correct label:", true_name)
    print("Predicted label:", pred_name)
    print("Largest pixel change (out of 255):",
          (noise_i.abs().max() * 255).item())