"""Blend seam support and material density using 3D strain."""

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .drape import Drape, DrapeOptions, bounded_shift, interpolate_cage, time_filter
from .geometry import guide_legs, neutral
from .hem import Hem
from .pattern import smoothstep


@dataclass(frozen=True)
class AdaptiveOptions(DrapeOptions):
    pitch: float = 0.0022
    sigma: float = 0.78
    smoothing: float = 2.8
    limit: float = 0.016
    lag: float = 0.15
    width: float = 0.995
    depth: float = 1.23
    roundness: float = 0.064
    twist: float = 0.79
    bend: float = 0.43
    cuff: float = 0.86
    overhang: float = 0.022
    lining: float = 0.72
    shrink: float = 0.68
    clearance: float = 0.009
    contact: float = 0.90
    adjust_hem: float = 0.45
    shoulder: float = -0.27
    folds: float = 0.0052
    shading: float = 0.12
    start_strain: float = 0.096
    full_strain: float = 0.235
    speed_weight: float = 0.42
    hold: int = 3
    skin_smooth: float = 1.7
    skin_limit: float = 0.012
    skin_gain: float = 0.78
    keep: float = 0.91
    coat: float = 0.23
    grazing: float = 0.29
    trim: float = 0.07
    posterior: float = 0.62
    tint: float = 0.30
    residual: float = 0.68
    border_start: float = 0.79
    source_contrast: float = 0.0
    long_support: float = 0.0
    long_keep: float = 0.0
    rolloff: float = 0.0
    boost: float = 0.0
    rim_min: float = 0.0
    sustained: float = 0.0
    tuck: float = 0.0
    corner: float = 0.0
    register: float = 0.0
    replace_long: float = 0.0
    cuff_start: float = 0.46
    reconcile: float = 0.0
    taper: float = 0.0
    rim_shade: float = 0.0
    back_mix: float = 0.0
    hem_fit: float = 0.0
    shoulder_drop: float = 0.0
    long_width: float = 0.0
    clean_slit: bool = False
    follow_slit: float = 0.0
    soften_slit: float = 0.0
    slit_clearance: float = 0.0
    asymmetric: float = 0.0
    rear_prior: float = 0.0
    highlow: float = 0.0
    rim_response: float = 0.0
    coverage_limit: float = 0.0
    cuff_clean: float = 0.0
    stabilize: float = 0.0
    time_sigma: float = 2.45
    arc_smooth: float = 0.0
    ankle_support: float = 0.0
    print_limit: float = 0.0
    tangent_guard: float = 0.0
    rim_consensus: float = 0.0
    exterior: float = 0.0
    inner_rise: float = 0.0
    cluster: float = 0.0
    stripes: float = 0.0
    rim_kernel: float = 0.0
    underlayer: float = 0.0
    streamline: float = 0.0
    sag: float = 0.0
    train: float = 0.0
    flute: float = 0.0
    fine_rim: float = 0.0
    frequency: float = 2.6
    damping: float = 0.57
    amplitude: float = 0.045
    inertia: float = 0.85
    weight: float = 0.013
    allowance: float = 0.05
    stiffness: float = 0.78
    bending: float = 0.38
    iterations: int = 10


def strain_signal(rails, rest, length, fps, o):
    """Estimate the need for support from relative motion of the two rails."""
    span = (rails[:, :, 1] - rails[:, :, 0]) * 0.5
    increase = (span.norm(dim=-1) - rest[None]).clamp_min(0).amax(1)
    speed = (span[1:] - span[:-1]).norm(dim=-1).amax(1)
    speed = torch.cat((increase.new_zeros(1), speed)) * fps / 30.0
    signal = (increase + o.speed_weight * speed) / length
    hold = round(o.hold * fps / 30.0)
    if hold:
        signal = F.max_pool1d(signal[None, None], 2 * hold + 1, 1, hold)[0, 0]
    signal = time_filter(signal[:, None], max(0.55, fps / 18.0))[:, 0]
    local = smoothstep((signal - o.start_strain) / (o.full_strain - o.start_strain))
    if o.sustained:
        # Repeated large strides need a continuous sheet even while the feet
        # pass each other. Use only a statistic of the motion itself.
        sustained = smoothstep((torch.quantile(signal, 0.88) - 0.18) / 0.145)
        local = local + (1.0 - local) * (o.sustained * sustained)
    return local.clamp(0.0, 1.0)


class FabricColor:
    """Low-frequency color prior and learned RGB residuals at material landmarks."""

    def __init__(self, a, c):
        x = neutral(a)
        idx = torch.where(a["cloth"] & ~a["protected"] & (a["opacity"][:, 0] > 0.20))[0]
        h = torch.linspace(0.005, c.length, 46, device=x.device)
        k = torch.arange(88, device=x.device)
        theta = k * (2 * torch.pi / len(k))
        row = (h / c.length * (len(c.height) - 1)).round().long()
        center = guide_legs(a, a["joints"][None], h)[0].mean(1)
        sample = center[:, None].expand(-1, len(k), -1).clone()
        sample[:, :, 0] += c.radius[row, None] * torch.sin(theta)
        sample[:, :, 2] += c.depth[row, None] * torch.cos(theta)
        near = cKDTree(x[idx].cpu().numpy()).query(sample.flatten(0, 1).cpu().numpy(), k=14)[1]
        self.nb = idx[torch.as_tensor(near, device=x.device)]
        sq = (x[self.nb] - sample.reshape(-1, 1, 3)).square().sum(-1)
        self.w = torch.softmax(-sq / (2 * 0.024**2) + a["opacity"][self.nb, 0].log(), 1)
        self.shape = c.front.shape[:2]
        self.c0 = a["shs"][:, 0]
        self.neutral = self.query(self.c0)
        self.bias = (self.neutral - c.front).clamp(-0.12, 0.12)

    def query(self, color):
        rgb = (color[self.nb] * self.w[:, :, None]).sum(1).view(46, 88, 3)
        return interpolate_cage(rgb, *self.shape)


class Adaptive(Drape):
    def __init__(self, a, m, c, opt, hem):
        if c.rise_m > 0 and opt.arc_smooth:
            # Pixels between the legs at an asymmetric hem describe the rear
            # panel. Avoid reproducing their step function at the front rim.
            opt = replace(opt, hem=(1.0 - opt.arc_smooth) * opt.hem)
        if opt.rim_kernel:
            from .stitch import regularize_rim

            c = replace(c, hem=regularize_rim(c.hem, opt.rim_kernel / opt.pitch))
        has_slit = opt.clean_slit and bool(c.opening.any())
        if has_slit and opt.slit_clearance:
            opt = replace(opt, clearance=opt.clearance + opt.slit_clearance)
        super().__init__(a, m, c, opt)
        self.signal = strain_signal(self.rails, self.span, c.length, m["fps"], opt)
        self.articulation = None
        if has_slit and (opt.follow_slit or opt.soften_slit):
            from .openings import ArticulatedOpening

            self.articulation = ArticulatedOpening(self)
        if opt.elastic:
            from .elastic import simulate

            self.cage = self.cage + opt.elastic * simulate(self)
        if opt.streamline:
            from .stitch import streamline

            streamline(self, opt.streamline)
        if opt.stabilize:
            from .stitch import steady_cage

            steady_cage(self, opt.stabilize, opt.time_sigma)
        self.rear = smoothstep((-c.uz + 0.06) / 0.65)[None]
        self.margin = smoothstep((1.0 - self.d[:, None]) / max(opt.trim, 1.0e-5))
        self.frontal = 1.0 - self.rear * (1.0 - opt.posterior)
        self.x0 = neutral(a)
        self.body_amount = smoothstep(((a["joints"][0, 1] - self.x0[:, 1]) - 0.015) / 0.145)
        self.body_amount *= a["cloth"] & ~a["protected"]
        self.motion_delta = None
        if opt.skin_smooth:
            trans = m["matrices"][:, :, :3].clone()
            trans[:, :, :, 3] += m["trans"][:, None]
            self.motion_delta = time_filter(trans, opt.skin_smooth * m["fps"] / 30.0) - trans
        self.color_field = None
        if opt.tint or opt.residual or opt.back_mix:
            self.color_field = FabricColor(a, c)
        self.drop = None
        if opt.register:
            self.initial_color, self.drop = fit_projection(a, c, opt)
        else:
            self.initial_color = c.front
        if opt.stripes:
            from .weave import periodic_stripes

            self.initial_color = periodic_stripes(self.initial_color, c.registration, opt.stripes)
        if opt.tint:
            self.initial_color = (
                self.initial_color + opt.tint * self.rear[:, :, None] * self.color_field.bias
            )
        if opt.back_mix:
            # Backside color should follow what the initial avatar predicts.
            # Transport a bounded portion of the single-view pattern around it.
            behind = smoothstep((-c.uz + 0.17) / 0.78)[None, :, None]
            target = (self.color_field.neutral - self.initial_color).clamp(-0.30, 0.30)
            self.initial_color = self.initial_color + opt.back_mix * behind * target
        if opt.rim_shade:
            from .stitch import rim_shade

            self.initial_color = rim_shade(c, self.initial_color, opt.rim_shade)
        if opt.source_contrast:
            self.initial_color = material_contrast(self.initial_color, opt.source_contrast)
        if opt.print_limit:
            # Preserve the source frequency on frontal views. Limit projected
            # high-frequency energy on a guessed rear/side panel.
            tile = self.initial_color.permute(2, 0, 1)[None]
            padded = F.pad(
                F.pad(tile, (4, 4, 0, 0), mode="circular"), (0, 0, 4, 4), mode="replicate"
            )
            low = F.avg_pool2d(padded, 9, 1)[0].permute(1, 2, 0)
            contrast = self.initial_color - low
            freq = smoothstep((contrast.square().mean().sqrt() - 0.022) / 0.078)
            irregular = smoothstep((0.48 - c.uz) / 1.25)[None, :, None]
            self.initial_color = self.initial_color - opt.print_limit * freq * irregular * contrast
        self.pose_color = self.initial_color
        h = (a["joints"][0, 1] - self.x0[:, 1]) / c.length
        self.rim = smoothstep((self.d - opt.border_start) / 0.16)[:, None]
        self.long = float(max(0, min(1, (c.length - 0.62) / 0.26)))
        if c.rise_m > 0 and opt.asymmetric:
            self.long = 1.0 - opt.highlow * (1.0 - self.long)
        # Localize the original, broad support in intrinsic garment coordinates.
        self.elastic_band = smoothstep((self.d - opt.cuff_start) / 0.27)[:, None]
        self.overlap = self.long * smoothstep((h - opt.cuff_start) / 0.27)
        if opt.reconcile:
            from .stitch import label_consensus

            self.orphans = label_consensus(a, self.x0, h)
            self.retain = self.retain * (1.0 - opt.reconcile * self.orphans.float())
        if opt.rim_consensus:
            from .stitch import duplicate_rim

            self.rim_duplicates = duplicate_rim(a, self.x0, h, c.length)
        if opt.exterior:
            from .stitch import exterior_material

            self.exterior = exterior_material(a, c, self.x0, h, opt.fine_rim)
            if opt.cluster:
                from .stitch import expand_cluster

                extended = expand_cluster(a, self.x0, h, c.length, self.exterior)
                self.exterior = torch.lerp(self.exterior, extended, opt.cluster)
        if opt.underlayer:
            from .stitch import Underlayer

            self.underlayer = Underlayer(a, self.x0, h, c.length, len(c.height))
        self.coverage = None
        if opt.coverage_limit:
            from .stitch import diffuse_coverage

            self.coverage = diffuse_coverage(a, c, self.x0, h)
        self.relative_height = h
        if opt.boost:
            # Enhance only observed, repeatable material contrast. Estimate
            # variation from the source chart, not from the target sequence.
            tex = c.front.permute(2, 0, 1)[None]
            x = F.avg_pool2d(tex, 9, 1, 4, count_include_pad=False)
            diff = c.front - x[0].permute(1, 2, 0)
            freq = smoothstep((diff.square().mean().sqrt() - 0.003) / 0.040)
            self.extra = opt.boost * freq
        else:
            self.extra = 0.0
        self.edge = Hem(self, hem)

    def positions(self, t):
        p = super().positions(t)
        o = self.opts
        if self.drop is not None:
            p = p + (self.drop * (1.0 - self.signal[t]))[:, :, None] * self.down
        if o.long_width:
            expand = o.long_width * self.long * (1.0 - self.signal[t]) * self.elastic_band
            p = p + expand[:, :, None] * self.ax[t, :, None] * self.c.ux[None, :, None]
        if o.ankle_support:
            # Round, weighted train on long skirts. Contact follows the ankle;
            # the centre panel remains free to swing between the feet.
            edge = smoothstep((self.d - 0.70) / 0.30)[:, None]
            lower = self.long * self.signal[t] * o.ankle_support * edge
            lateral = self.c.ux.square()[None]
            bias = lower * lateral
            p = p + bias[:, :, None] * (
                0.018 * self.down + 0.009 * self.bx[t, :, None] * self.c.ux[None, :, None]
            )
        if o.taper:
            from .stitch import waist_taper

            p = waist_taper(self, t, p, o.taper)
        if o.tuck or o.corner:
            # Round off extended lower corners over a finite band. Leave the
            # medial texture, limb displacements, waist, and shoes unchanged.
            edge = smoothstep((self.d - 0.81) / 0.19)[:, None, None]
            u = self.c.ux[None, :, None]
            z = self.c.uz[None, :, None]
            radial = self.ax[t, :, None] * u + self.az[t, :, None] * z
            rad = radial - (radial @ self.down)[..., None] * self.down
            weight = self.signal[t] * edge * (0.27 + 0.73 * u.square())
            p = p + weight * (o.corner * self.down - o.tuck * rad)
        if o.sag or o.train or o.flute:
            from .hem_contact import free_edge

            p = free_edge(self, t, p)
        return self.edge.surface(self, t, p)

    def base_pose(self, b, t):
        o = self.opts
        if o.underlayer:
            b = self.underlayer.apply(b, self.rails[t], self.signal[t] * o.underlayer)
        if self.coverage is not None:
            width_change = self.coverage * (o.coverage_limit * self.signal[t])
            b = replace(b, scale=b.scale * (1.0 - width_change[:, None]))
        if self.motion_delta is None or not o.skin_gain:
            return b
        affine = (self.a["weights"] @ self.motion_delta[t].flatten(1)).view(-1, 3, 4)
        delta = (affine[:, :, :3] @ self.x0[:, :, None]).squeeze(-1) + affine[:, :, 3]
        # Sub-centimetre correction of the original garment's trajectory. Body,
        # shoes, and the learned non-rigid deformation are left untouched.
        amount = self.body_amount * (1.0 - self.signal[t]) * o.skin_gain
        return replace(b, xyz=b.xyz + bounded_shift(delta, o.skin_limit) * amount[:, None])

    def opacities(self, t):
        c, o = self.c, self.opts
        need = self.signal[t]
        # Only the near-frontal portion receives a detailed overlay on ordinary
        # steps. At extension the entire periodic surface participates.
        gaze = F.normalize(self.c0[t], dim=-1)
        n = (self.bx[t] * gaze).sum(-1)[:, None] * c.ux + (self.bz[t] * gaze).sum(-1)[
            :, None
        ] * c.uz
        incidence = smoothstep((n.abs() - o.grazing) / 0.38)
        factor = self.frontal * self.margin * incidence * o.coat
        stand_keep = o.keep * (1.0 - self.long * o.long_keep)
        base = self.retain + (1.0 - self.retain) * (stand_keep * (1.0 - need))
        if o.rolloff or o.boost or o.long_support:
            face = (self.root[t, 2, 2].abs() - 0.37) / 0.54
            reliability = (1.0 - o.rolloff) + o.rolloff * smoothstep(face)
            factor = factor * reliability
            detail = (self.extra + o.long_support * self.long) * self.margin
            factor = factor + (1.0 - factor) * detail * incidence * reliability
        if o.rim_min:
            center = (1.0 - c.ux.square())[None]
            factor = torch.maximum(factor, o.rim_min * self.rim * center)
        replace = o.replace_long
        if o.rear_prior:
            # On an unobserved side retain more of the original 3D appearance,
            # while keeping dedicated central coverage during large strains.
            rear = smoothstep((self.root[t, 2, 2] + 0.47) / 0.97)
            factor *= 1.0 - o.rear_prior * rear
            replace = replace * (1.0 - o.rear_prior * rear)
        if o.replace_long:
            band = replace * self.long * self.elastic_band
            factor = factor + band * (1.0 - factor)
            base = torch.lerp(base, self.retain, self.overlap * replace)
        if o.cuff_clean and c.rise_m > 0.0:
            # A raised front has no matching fabric below it. Taper out the
            # old, straight hem where the two surfaces would otherwise overlap.
            band = smoothstep((self.d - 0.47) / 0.20)[:, None]
            clear = smoothstep((self.relative_height - 0.45) / 0.18)
            factor = factor + o.cuff_clean * band * (1.0 - factor)
            base = torch.lerp(base, self.retain, o.cuff_clean * clear)
        if o.rim_response:
            # The low-strain perimeter is anchored by the learned 3D splats.
            # A small medial support remains in the last row to close a notch.
            blend = self.rim * o.rim_response * (1.0 - self.long)
            angular = (1.0 - c.ux.square())[None]
            factor = factor * (1.0 - blend * (1.0 - 0.20 * angular))
        if o.tangent_guard:
            # Many almost transparent splats can stack along a tangent to form
            # a second narrow silhouette. Use the local incidence, not an RGB mask.
            blend = (
                o.tangent_guard * (1.0 - self.long) * (1.0 - smoothstep((n.abs() - 0.12) / 0.32))
            )
            factor = factor * (1.0 - blend)
        if o.rim_consensus:
            base = base * (1.0 - self.rim_duplicates.float() * (o.rim_consensus * need))
        if o.exterior:
            base = base * (1.0 - self.exterior * (o.exterior * need))
        field = self.material_alpha if self.articulation is None else self.articulation.alpha(t)
        opacity = field * torch.lerp(factor.flatten(), torch.ones_like(field), need)
        # At low tension many faint samples accumulate along grazing angles.
        edge = self.edge.options
        grazing = 1.0 - smoothstep((n.abs() - edge.angle) / 0.26)
        relaxed = 1.0 - smoothstep(need / edge.relaxed_range)
        strength = 0.99 * (1.0 - self.long * (1.0 - edge.long_grazing))
        opacity = opacity * (1.0 - grazing.flatten() * strength * relaxed)
        fade = smoothstep((need - 0.08) / 0.53)
        return base * (1.0 - self.edge.fringe * fade), opacity

    def __call__(self, b, t):
        if self.opts.residual:
            rgb = self.color_field.query(b.color - self.color_field.c0).clamp(-0.035, 0.035)
            self.pose_color = (self.initial_color + self.opts.residual * rgb).clamp(0, 1)
        return super().__call__(self.base_pose(b, t), t)


def material_contrast(texture, amount):
    """Partial inverse of footprint attenuation in the immutable material chart.

    Apply a local-range limiter to avoid halos at folds. This function has
    no screen-space input and its output does not change between frames.
    """
    tile = texture.permute(2, 0, 1)[None]
    padded = F.pad(F.pad(tile, (2, 2, 0, 0), mode="circular"), (0, 0, 2, 2), mode="replicate")
    low = F.avg_pool2d(padded, 5, 1)
    lo = -F.max_pool2d(-padded, 5, 1)
    hi = F.max_pool2d(padded, 5, 1)
    result = tile + amount * (tile - low)
    return torch.maximum(torch.minimum(result, hi), lo)[0].permute(1, 2, 0)


def fit_projection(a, c, opts):
    """Reproject only reliably front-facing, unoccluded source material once."""
    reg = c.registration
    if reg is None:
        raise ValueError("Source registration requires the reference material chart")
    # Explicitly use a one-frame skeletal fit. This prevents a target motion
    # (including the first frame of a driven clip) from leaking into the atlas.
    source = reg["source"]
    surface = Drape(a, source, c, replace(opts, lining=0.0, smoothing=0.0, lag=0.0, elastic=0.0))
    xyz = surface.positions(0)
    drop = None
    if opts.hem_fit or opts.shoulder_drop:
        from .stitch import source_correction

        drop = source_correction(c, xyz, opts.hem_fit, opts.shoulder_drop)
        xyz = xyz + drop[:, :, None] * surface.down
    proj = xyz @ c.camera.T
    uv = proj[:, :, :2] / proj[:, :, 2:].clamp_min(0.01) - 0.5
    h, w = reg["tex"].shape[:2]

    def sample(im, q):
        n = q.new_tensor([w, h])
        grid = 2 * (q + 0.5) / n - 1.0
        value = F.grid_sample(
            im.permute(2, 0, 1)[None],
            grid[None],
            align_corners=False,
            mode="bilinear",
            padding_mode="border",
        )
        return value[0].permute(1, 2, 0)

    valid = sample(reg["safe"][:, :, None], uv)
    facing = smoothstep((c.uz[None, :, None] - 0.33) / 0.46)
    # Blend coordinates before sampling so there is only one print edge.
    offset = bounded_shift(uv - reg["uv"], 20.0)
    weight = opts.register * facing * valid
    corrected = reg["uv"] + weight * offset
    value = sample(reg["tex"], corrected)
    return torch.where(weight > 0.0, value, c.front), drop
