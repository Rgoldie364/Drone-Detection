"""Synthetic receiver samples and the detector configuration for the two replays."""

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image
import torch

from DetectorBridge import DetectorService, read_spectrogram
from detector2 import DroneRF_CNN, MahalanobisOOD


CENTER_HZ = 2_440_000_000
SAMPLE_RATE_HZ = 2_000_000
FFT_SIZE = 64
FRAMES = 64
RECEIVER = {"receiver_latitude": 35.0, "receiver_longitude": -92.0,
            "reference_heading_deg": 0, "calibration_id": "demo-30-degree-steps"}


def capture(kind, seed):
    """Produce one buffer of signed 8-bit I/Q pairs from the simulated omni SDR."""
    rng = np.random.default_rng(seed)
    size = FRAMES * FFT_SIZE
    noise = rng.normal(size=size) + 1j * rng.normal(size=size)
    samples = 0.012 * noise
    if kind == "hopping":
        # A narrow tone changes FFT bins every eight frames.
        bins = np.array([-14, 6, 17, -5])
        dwell = np.arange(size) // (8 * FFT_SIZE)
        frequency = bins[(dwell + rng.integers(4)) % len(bins)] * SAMPLE_RATE_HZ / FFT_SIZE
        phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE_HZ + rng.uniform(0, 2 * np.pi)
        samples += rng.uniform(0.58, 0.68) * np.exp(1j * phase)
    elif kind == "wideband":
        # An unfamiliar, strong broadband emission turns on and off in bursts.
        active = (np.arange(size) // (4 * FFT_SIZE)) % 2 == 0
        signal = rng.normal(size=size) + 1j * rng.normal(size=size)
        samples += 0.32 * signal * active
    elif kind != "floor":
        raise ValueError(f"Unknown fixture waveform {kind!r}")
    pairs = np.column_stack((samples.real, samples.imag))
    return np.rint(127 * np.clip(pairs, -1, 1)).astype(np.int8)


def recording(iq):
    """Convert the receiver buffer into the PNG consumed by the station reader."""
    pairs = iq.astype(np.float32) / 127
    samples = pairs[:, 0] + 1j * pairs[:, 1]
    window = np.hanning(FFT_SIZE)
    frames = samples.reshape(-1, FFT_SIZE) * window
    spectrum = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1) / window.sum()
    db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-8))
    pixels = np.rint(255 * np.clip((db.T[::-1] + 65) / 65, 0, 1)).astype(np.uint8)
    png = BytesIO()
    Image.fromarray(pixels).convert("RGB").save(png, format="PNG")
    strength_dbfs = 10 * np.log10(np.mean(np.abs(samples) ** 2))
    return png.getvalue(), round(float(strength_dbfs), 2)


def demo_detector(checkpoint):
    """Use the shipped feature extractor with a head and OOD fit for synthetic RF."""
    content = checkpoint.read_bytes()
    weights = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
    model = DroneRF_CNN(weights["classifier.weight"].shape[0])
    model.load_state_dict(weights)
    model.eval()
    kinds = ("hopping", "floor")

    def features(seeds):
        batch = [read_spectrogram(recording(capture(kind, seed))[0])
                 for kind in kinds for seed in seeds]
        with torch.no_grad():
            return model(torch.cat(batch), return_features=True)[1]

    fit_seeds = range(12)
    labels = torch.arange(len(kinds)).repeat_interleave(len(fit_seeds))
    ood = MahalanobisOOD().fit(features(fit_seeds), labels)
    ood.calibrate_threshold(features(range(100, 124)))

    # Nearest-centroid logits from squared Euclidean distances, minus the common term.
    centers = torch.stack([ood.class_means[i] for i in range(len(kinds))]).float()
    model.classifier = torch.nn.Linear(centers.shape[1], len(kinds))
    with torch.no_grad():
        model.classifier.weight.copy_(2 * centers)
        model.classifier.bias.copy_(-centers.square().sum(dim=1))
    service = DetectorService()
    version = "synthetic-rf-demo-v1:" + hashlib.sha256(content).hexdigest()[:12]
    service.configure(model, ood, model_version=version,
                      class_names=["demo hopping tone", "demo receiver floor"],
                      class_mapping=["mini4k", "background"])
    return service


def sweep(peak_step, strength_dbfs, seed):
    """Replay two turns of the simulated stepper and directional SDR on the same channel."""
    # Relative directional receiver gain in dB at consecutive 30-degree stops.
    gain = np.roll([0, -5, -11, -16, -20, -23, -25, -23, -20, -16, -11, -5], peak_step)
    readings = strength_dbfs + gain + np.random.default_rng(seed).normal(0, 0.5, (2, len(gain)))
    peaks = np.argmax(readings, axis=1)
    if peaks[0] != peaks[1]:
        return {"bearing_deg": None, "uncertainty_deg": None}
    return {"bearing_deg": int(peaks[0]) * 30, "uncertainty_deg": 15}
