"""Untargeted attacks with an L-infinity budget.

Every attack is a function of the attacked models, a batch of images in [0, 1], their labels, the budget and the number
of steps, and returns the adversarial images. The step size is budget / steps, except for CWA. With several models, the
loss gradients are averaged over the models.
"""
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------------------- gradients
def input_gradient(model, x, y):
    x = x.clone().detach().requires_grad_(True)
    return torch.autograd.grad(F.cross_entropy(model(x), y), x)[0]


def mean_gradient(models, x, y):
    return sum(input_gradient(m, x, y) for m in models) / len(models)


def normalised(gradient, order=1):
    """Each image's gradient divided by its L1 or L2 norm."""
    flat = gradient.flatten(1)
    norm = flat.abs().sum(1) if order == 1 else flat.norm(dim=1)
    return gradient / norm.clamp_min(1e-12).view(-1, 1, 1, 1)


def project(adversarial, x, eps):
    """The nearest images within the budget around x and within [0, 1]."""
    return torch.min(torch.max(adversarial, x - eps), x + eps).clamp(0, 1)


def random_start(x, eps):
    return (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)


# ------------------------------------------------------------------------------------------- PGD, MI-FGSM and CWA
def pgd(models, x, y, eps, steps):
    adversarial = random_start(x, eps)
    for _ in range(steps):
        gradient = mean_gradient(models, adversarial, y)
        adversarial = project(adversarial + eps / steps * gradient.sign(), x, eps)
    return adversarial


def mi_fgsm(models, x, y, eps, steps):
    """The momentum iterative fast gradient sign method with momentum 1."""
    adversarial, momentum = x.clone(), torch.zeros_like(x)
    for _ in range(steps):
        momentum = momentum + normalised(mean_gradient(models, adversarial, y))
        adversarial = project(adversarial + eps / steps * momentum.sign(), x, eps)
    return adversarial


def cwa(models, x, y, eps, steps):
    """The Common Weakness attack for several surrogates, after Algorithm 1 of Chen et al. (ICLR 2024).

    Each step first lowers the loss of the averaged logits with a small step (eps / 15). It then takes one step per
    surrogate along the momentum of the normalised gradients (step size 50), and finally moves from the start of the
    step by eps / 5 along the sign of a second momentum, which collects the total change of these inner steps.
    """
    adversarial = x.clone()
    outer, inner = torch.zeros_like(x), torch.zeros_like(x)
    for _ in range(steps):
        start = adversarial
        leaf = adversarial.clone().requires_grad_(True)
        logits = sum(m(leaf) for m in models) / len(models)
        gradient = torch.autograd.grad(F.cross_entropy(logits, y), leaf)[0]
        adversarial = project(adversarial - eps / 15 * gradient.sign(), x, eps)
        for model in models:
            inner = inner + normalised(input_gradient(model, adversarial, y), order=2)
            adversarial = project(adversarial + 50 * inner, x, eps)
        outer = outer + (adversarial - start)
        adversarial = project(start + eps / 5 * outer.sign(), x, eps)
    return adversarial


# --------------------------------------------------------------------------------------------------- DI-TI-MI and SGM
def diverse_input(x, probability=0.7):
    """With the given probability, resize the batch to a random size and pad it with grey at a random position."""
    if torch.rand(1).item() >= probability:
        return x
    size = x.shape[-1]
    full = int(size * 330 / 299)
    new = int(torch.randint(size, full, (1,)))
    top, left = int(torch.randint(0, full - new, (1,))), int(torch.randint(0, full - new, (1,)))
    padding = (left, full - new - left, top, full - new - top)
    return F.pad(F.interpolate(x, size=(new, new), mode="nearest"), padding, value=0.5)


def gaussian_kernel(size=15, spread=3.0):
    """A kernel with `size` points between -spread and +spread standard deviations in each direction and sum 1."""
    w = torch.exp(-torch.linspace(-spread, spread, size) ** 2 / 2)
    return torch.outer(w, w) / w.sum() ** 2


def di_ti_mi(models, x, y, eps, steps):
    """MI-FGSM with diverse inputs and smoothed gradients."""
    kernel = gaussian_kernel().to(x)
    size = len(kernel)
    kernel = kernel.expand(3, 1, size, size)
    adversarial, momentum = x.clone(), torch.zeros_like(x)
    for _ in range(steps):
        gradient = torch.zeros_like(x)
        for model in models:
            gradient += input_gradient(lambda images: model(diverse_input(images)), adversarial, y) / len(models)
        gradient = F.conv2d(gradient, kernel, padding=size // 2, groups=3)
        momentum = momentum + normalised(gradient)
        adversarial = project(adversarial + eps / steps * momentum.sign(), x, eps)
    return adversarial


class ScaledGradient(torch.autograd.Function):
    """Returns its input. The gradient on the way back is multiplied by a factor."""

    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.factor, None


def sgm(models, x, y, eps, steps, decay=0.2):
    """PGD with the skip gradient method for ResNets.

    The gradient of a residual branch is scaled at its first layer, in every block except the first of each stage.
    """
    blocks = [block for m in models for stage in (m.net.layer1, m.net.layer2, m.net.layer3, m.net.layer4)
              for block in stage[1:]]
    hooks = [block.conv1.register_forward_pre_hook(lambda _, inputs: (ScaledGradient.apply(inputs[0], decay),))
             for block in blocks]
    try:
        return pgd(models, x, y, eps, steps)
    finally:
        for hook in hooks:
            hook.remove()


# --------------------------------------------------------------------------------------------- white-box attack
def pgd_on_vote(models, x, y, eps, steps):
    """PGD on the loss of the soft vote of an ensemble."""
    def vote_gradient(images):
        images = images.clone().detach().requires_grad_(True)
        # up to a constant, this is the log of the mean probability
        vote = torch.logsumexp(torch.stack([F.log_softmax(m(images), 1) for m in models]), 0)
        return torch.autograd.grad(F.nll_loss(vote, y), images)[0]

    adversarial = random_start(x, eps)
    for _ in range(steps):
        adversarial = project(adversarial + eps / steps * vote_gradient(adversarial).sign(), x, eps)
    return adversarial


# ------------------------------------------------------------------------------ achromatic and chromatic attacks
def channel_mean(v):
    """The mean of the three colour channels, repeated in every channel."""
    return v.mean(1, keepdim=True).expand_as(v)


class Achromatic:
    """Perturbations with the same value in all three channels."""

    @staticmethod
    def part(gradient):
        return channel_mean(gradient)

    @staticmethod
    def step(gradient):
        return gradient.sign()

    @staticmethod
    def project(perturbation, eps):
        return channel_mean(perturbation).clamp(-eps, eps)

    @staticmethod
    def start(uniform, eps):
        return uniform[:, :1].expand_as(uniform)


class Chromatic:
    """Perturbations whose three channels add up to zero in every pixel."""

    @staticmethod
    def part(gradient):
        return gradient - channel_mean(gradient)

    @staticmethod
    def step(gradient):
        """Raise the channel with the largest value and lower the one with the smallest."""
        up = torch.zeros_like(gradient).scatter_(1, gradient.argmax(1, keepdim=True), 1.0)
        return up - torch.zeros_like(gradient).scatter_(1, gradient.argmin(1, keepdim=True), 1.0)

    @staticmethod
    def project(perturbation, eps):
        """clip(perturbation - shift, -eps, eps), with the shift that makes the sum zero, found by bisection."""
        low = perturbation.amin(1, keepdim=True) - eps
        high = perturbation.amax(1, keepdim=True) + eps
        for _ in range(20):
            shift = (low + high) / 2
            too_low = (perturbation - shift).clamp(-eps, eps).sum(1, keepdim=True) > 0
            low, high = torch.where(too_low, shift, low), torch.where(too_low, high, shift)
        return (perturbation - (low + high) / 2).clamp(-eps, eps)

    @staticmethod
    def start(uniform, eps):
        return Chromatic.project(uniform, eps)


def restricted_pgd(kind):
    def attack(models, x, y, eps, steps):
        uniform = torch.empty_like(x).uniform_(-eps, eps)
        adversarial = (x + kind.start(uniform, eps)).clamp(0, 1)
        for _ in range(steps):
            step = kind.step(kind.part(mean_gradient(models, adversarial, y)))
            adversarial = (x + kind.project(adversarial - x + eps / steps * step, eps)).clamp(0, 1)
        return adversarial
    return attack


def restricted_mi_fgsm(kind):
    def attack(models, x, y, eps, steps):
        adversarial, momentum = x.clone(), torch.zeros_like(x)
        for _ in range(steps):
            momentum = momentum + normalised(kind.part(mean_gradient(models, adversarial, y)))
            step = kind.step(momentum)
            adversarial = (x + kind.project(adversarial - x + eps / steps * step, eps)).clamp(0, 1)
        return adversarial
    return attack


ATTACKS = {"PGD": pgd, "MI-FGSM": mi_fgsm, "CWA": cwa, "DI-TI-MI": di_ti_mi, "SGM": sgm, "PGD-on-vote": pgd_on_vote,
           "PGD-achromatic": restricted_pgd(Achromatic), "MI-FGSM-achromatic": restricted_mi_fgsm(Achromatic),
           "PGD-chromatic": restricted_pgd(Chromatic), "MI-FGSM-chromatic": restricted_mi_fgsm(Chromatic)}


# ---------------------------------------------------------------------------------------------------- 8-bit images
def attack_images(attacks, models, images, labels, eps, steps, seed, device, batch_size=16):
    """Attack a set of 8-bit images with several attacks and round the results to 8 bits.

    `eps` is in units of 1/255. The seed fixes the random starts and the random sizes of the diverse inputs.
    """
    torch.manual_seed(seed)
    results = {name: [] for name in attacks}
    for i in range(0, len(images), batch_size):
        x, y = images[i:i + batch_size].float().div(255).to(device), labels[i:i + batch_size].to(device)
        for name in attacks:
            adversarial = ATTACKS[name](models, x, y, eps / 255, steps).detach().cpu()
            if not torch.isfinite(adversarial).all():
                raise SystemExit(f"{name} returned values that are not finite")
            original = images[i:i + batch_size].float()
            change = (torch.round(adversarial * 255) - original).clamp(-eps, eps)
            results[name].append((original + change).clamp(0, 255).to(torch.uint8))
    return {name: torch.cat(parts) for name, parts in results.items()}


def colour_share(v):
    """Share of the squared length of v that is left after the mean of the channels is removed, for every image."""
    v = v / v.abs().flatten(1).amax(1).clamp_min(1e-30).view(-1, 1, 1, 1)               # avoids an underflow
    total = (v ** 2).flatten(1).sum(1)
    return torch.where(total > 0, ((v - channel_mean(v)) ** 2).flatten(1).sum(1) / total, torch.nan)


def perturbation_size_and_colour(adversarial, images):
    """Root mean square (in units of 1/255) and colour share of the perturbation of every image."""
    change = adversarial.float() - images.float()
    return (change ** 2).flatten(1).mean(1).sqrt().numpy(), colour_share(change).numpy()
