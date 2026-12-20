"""ApolloX cell-control hook and niobate reciprocal-space order screen."""
from itertools import product
import numpy as np

N_STEPS = 5000
OBSERVED_STEPS = (1, 2500, 5000)


def cell_measurement(cell):
    a = np.asarray(cell, dtype=float)
    return {"cell_A": a.tolist(), "gram_A2": (a @ a.T).tolist(), "volume_A3": float(abs(np.linalg.det(a)))}


def scale_to_volume(cell, volume):
    matrix = np.asarray(cell, dtype=float)
    old = abs(np.linalg.det(matrix))
    if min(old, volume) <= 0 or not np.isfinite(matrix).all() or not np.isfinite(volume):
        raise ValueError("Invalid source cell or target volume")
    return matrix * (volume / old)**(1/3)


def reciprocal(cell):
    limit=int(np.ceil(np.linalg.norm(cell,axis=1).max()*8/(2*np.pi)))
    h=np.asarray([v for v in product(range(-limit,limit+1),repeat=3) if v>(0,0,0)])
    q=np.linalg.norm(2*np.pi*h@np.linalg.inv(cell).T,axis=1)
    keep=(1.2<=q)&(q<=8)
    return {tuple(v):float(x) for v,x in zip(h[keep],q[keep],strict=True)}


def phase(frac, vectors):
    h=np.asarray(list(vectors))
    theta=2*np.pi*frac@h.T
    power=np.cos(theta).mean(axis=0)**2+np.sin(theta).mean(axis=0)**2
    i=int(power.argmax())
    return {"peak":float(power[i]),"hkl":h[i].tolist(),"q_inverse_A":vectors[tuple(h[i])],"hkl_count":len(h),
            "pass_0_30":bool(power[i]<.3),"pass_0_20":bool(power[i]<.2)}


class AuditedCell:
    def __init__(self, model, torch, lattice_matrix, job, expected_cell, frac_to_cart, cart_to_frac):
        self.model = model
        self.torch = torch
        self.lattice_matrix = lattice_matrix
        self.mode = job["cell_mode"]
        self.expected_cell = expected_cell
        self.native_f2c = frac_to_cart
        self.native_c2f = cart_to_frac
        self.decoder_steps = self.f2c_steps = self.c2f_steps = 0
        self.decoded = False
        self.observed = {}

    def __getattr__(self, name):
        return getattr(self.model, name)

    def decode_stats(self, *args, **kwargs):
        from ase.cell import Cell
        if self.decoded:
            raise ValueError("Native sampler decoded cell twice")
        output, lengths, angles = self.model.decode_stats(*args, **kwargs)
        self.decoded = True
        self.predicted = self.lattice_matrix(lengths, angles).detach().cpu().numpy()
        if self.mode == "reference":
            params = Cell(self.expected_cell).cellpar()
            lengths = self.torch.as_tensor(params[:3], device=lengths.device, dtype=lengths.dtype).expand_as(lengths).contiguous()
            angles = self.torch.as_tensor(params[3:], device=angles.device, dtype=angles.dtype).expand_as(angles).contiguous()
        elif self.mode == "scaled":
            target_volume = abs(np.linalg.det(self.expected_cell))
            predicted_volume = np.abs(np.linalg.det(self.predicted.astype(np.float64)))
            if not np.isfinite(predicted_volume).all() or (predicted_volume <= 0).any():
                raise ValueError("Scaled intervention received an invalid predicted lattice")
            factors = self.torch.as_tensor((target_volume / predicted_volume)**(1/3), dtype=lengths.dtype, device=lengths.device)
            lengths = lengths * factors[:, None]
        elif self.mode == "reference_echo":
            lengths, angles = lengths.clone(), angles.clone()
        elif self.mode == "scaled_echo":
            lengths = lengths * 1.0
        elif self.mode != "predicted":
            raise ValueError(f"Unknown sampler cell mode: {self.mode}")
        self.lengths, self.angles = lengths, angles
        self.effective = self.lattice_matrix(lengths, angles).detach().cpu().numpy()
        if not np.isfinite(self.effective).all():
            raise ValueError("Native sampler has a non-finite effective cell")
        if self.mode == "reference":
            expected = cell_measurement(self.expected_cell)
            if not np.allclose(self.effective @ self.effective.transpose(0,2,1), expected["gram_A2"], atol=2e-4, rtol=2e-6):
                raise ValueError("Effective native lattice differs from requested reference Gram matrix")
        if self.mode == "scaled" and not np.allclose(np.abs(np.linalg.det(self.effective)), target_volume, atol=2e-4, rtol=2e-6):
            raise ValueError("Scaled native lattice volume differs from requested volume")
        return output, lengths, angles

    def assert_cell(self, lengths, angles):
        if not self.decoded or lengths is not self.lengths or angles is not self.angles:
            raise ValueError("A native sampler consumer used a different lattice tensor")

    def decoder(self, z, coords, atoms, counts, lengths, angles):
        self.assert_cell(lengths, angles)
        self.decoder_steps += 1
        if self.decoder_steps in OBSERVED_STEPS:
            self.observed[self.decoder_steps] = self.lattice_matrix(lengths, angles).detach().cpu().numpy()
        return self.model.decoder(z, coords, atoms, counts, lengths, angles)

    def frac_to_cart(self, coords, lengths, angles, counts):
        self.assert_cell(lengths, angles)
        self.f2c_steps += 1
        return self.native_f2c(coords, lengths, angles, counts)

    def cart_to_frac(self, coords, lengths, angles, counts):
        self.assert_cell(lengths, angles)
        self.c2f_steps += 1
        return self.native_c2f(coords, lengths, angles, counts)

    def receipts(self, output, count):
        self.assert_cell(output["lengths"], output["angles"])
        if (self.decoder_steps, self.f2c_steps, self.c2f_steps) != (N_STEPS,) * 3:
            raise ValueError("Native decoder or lattice conversion call count changed")
        if tuple(self.observed) != OBSERVED_STEPS:
            raise ValueError("Missing first, midpoint or final decoder lattice audit")
        return [{"predicted": cell_measurement(self.predicted[i]),
                 "denoising": {str(step): cell_measurement(matrix[i]) for step, matrix in self.observed.items()},
                 "decoder_calls": self.decoder_steps, "frac_to_cart_calls": self.f2c_steps,
                 "cart_to_frac_calls": self.c2f_steps} for i in range(count)]



def late_rescale(atoms, target_volume, paired_cell):
    """Map A to the recorded B cell with unchanged fractional coordinates."""
    expected = scale_to_volume(atoms.cell.array, target_volume)
    np.testing.assert_allclose(paired_cell, expected, rtol=2e-6, atol=1e-5)
    copy = atoms.copy()
    copy.set_cell(paired_cell, scale_atoms=True)
    np.testing.assert_allclose(copy.get_scaled_positions(wrap=False),
                               atoms.get_scaled_positions(wrap=False), rtol=0, atol=1e-12)
    return copy
