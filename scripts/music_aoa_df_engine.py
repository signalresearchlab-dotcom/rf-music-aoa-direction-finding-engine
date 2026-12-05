#!/usr/bin/env python3
"""
Signal Research Lab — Multi-Antenna Phase-Interferometer & MUSIC Super-Resolution
Angle-of-Arrival (AoA) Emitter Direction-Finding Engine (8-Element ULA)
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def steering_vector(m_elements: int, theta_deg: float, d_over_lambda: float = 0.5) -> np.ndarray:
    m = np.arange(m_elements, dtype=float)
    theta_rad = math.radians(theta_deg)
    return np.exp(-1j * 2.0 * np.pi * d_over_lambda * m * math.sin(theta_rad))

def run_music_aoa_direction_finding() -> dict:
    m_ant = 8              # 8-element phase-coherent Uniform Linear Array (ULA)
    n_snap = 4096          # Coherent IQ snapshots per antenna channel
    d_lam = 0.5            # Half-wavelength element spacing (no grating lobes)
    rng = np.random.default_rng(2026)

    # 3 Simultaneous Emitters: -34.5 deg + two closely-spaced targets (+12.0 deg & +18.5 deg)
    # Note: Conventional Bartlett beamformer fails to resolve +12.0 deg vs +18.5 deg (Rayleigh limit ~ 14.5 deg)
    emitters = [
        {"id": "Emitter_A", "aoa_deg": -34.5, "snr_db": 18.0},
        {"id": "Emitter_B", "aoa_deg":  12.0, "snr_db": 16.0},
        {"id": "Emitter_C", "aoa_deg":  18.5, "snr_db": 15.0},
    ]

    A = np.column_stack([steering_vector(m_ant, e["aoa_deg"], d_lam) for e in emitters])
    S = np.zeros((len(emitters), n_snap), dtype=np.complex128)
    for k, e in enumerate(emitters):
        amp = 10.0 ** (e["snr_db"] / 20.0)
        # Uncorrelated baseband QPSK/Gaussian waveforms per emitter
        syms = (rng.choice([-1, 1], size=n_snap) + 1j * rng.choice([-1, 1], size=n_snap)) / math.sqrt(2.0)
        S[k, :] = amp * syms

    noise = (rng.standard_normal((m_ant, n_snap)) + 1j * rng.standard_normal((m_ant, n_snap))) / math.sqrt(2.0)
    X = A @ S + noise

    # 1. Sample Spatial Covariance Matrix R_xx & Eigenvalue Decomposition
    R_xx = (X @ X.conj().T) / n_snap
    eigvals, eigvecs = np.linalg.eigh(R_xx)
    idx_desc = np.argsort(eigvals)[::-1]
    eigvals = np.real(eigvals[idx_desc])
    eigvecs = eigvecs[:, idx_desc]

    # Automated Source Count via Eigenvalue Gap (Signal Subspace vs Noise Subspace)
    ratios = eigvals[:-1] / np.maximum(eigvals[1:], 1e-12)
    est_sources = int(np.argmax(ratios) + 1)
    U_n = eigvecs[:, est_sources:]
    P_noise = U_n @ U_n.conj().T

    # 2. Scan Azimuth Grid (-90 to +90 deg at 0.1 deg step) for Conventional Bartlett vs MUSIC
    scan_deg = np.linspace(-90.0, 90.0, 1801)
    bartlett_spec = np.zeros_like(scan_deg)
    music_spec = np.zeros_like(scan_deg)

    for i, th in enumerate(scan_deg):
        a = steering_vector(m_ant, float(th), d_lam)
        bartlett_spec[i] = float(np.real(a.conj().T @ R_xx @ a))
        denom = float(np.real(a.conj().T @ P_noise @ a))
        music_spec[i] = 1.0 / max(denom, 1e-12)

    bartlett_db = 10.0 * np.log10(bartlett_spec / np.max(bartlett_spec))
    music_db = 10.0 * np.log10(music_spec / np.max(music_spec))

    # Local peak extraction on MUSIC pseudospectrum
    peaks = []
    for i in range(1, len(music_db) - 1):
        if music_db[i] > -15.0 and music_db[i] > music_db[i - 1] and music_db[i] > music_db[i + 1]:
            peaks.append((float(music_db[i]), float(scan_deg[i])))
    peaks.sort(reverse=True)
    detected_angles = sorted([round(ang, 2) for _, ang in peaks[:est_sources]])
    true_angles = sorted([e["aoa_deg"] for e in emitters])
    bearing_errors = [round(abs(d - t), 3) for d, t in zip(detected_angles, true_angles)]

    # Generate 4-Panel Phase-Interferometer & MUSIC Direction-Finding Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Panel 1: Eigenvalue Spectrum (3 Signal Eigenvalues vs 5 Noise Floor Eigenvalues)
    bar_cols = ["#10b981" if i < est_sources else "#475569" for i in range(m_ant)]
    axs[0, 0].bar(np.arange(1, m_ant + 1), 10.0 * np.log10(eigvals), color=bar_cols, width=0.55)
    axs[0, 0].set_title(f"1. Spatial Covariance R_xx Eigenvalue Subspace Split ({est_sources} Emitters Detected)", color="white", fontsize=10.5)
    axs[0, 0].set_xlabel("Eigenvalue Index (1 – 8 Antennas)", color="#94a3b8")
    axs[0, 0].set_ylabel("Eigenvalue Power (dB)", color="#94a3b8")

    # Panel 2: Bartlett Beamforming vs MUSIC Super-Resolution AoA Spectrum
    axs[0, 1].plot(scan_deg, bartlett_db, color="#f59e0b", lw=1.4, linestyle="--", label="Conventional Bartlett Beamformer (Blurs +12° & +18.5°)")
    axs[0, 1].plot(scan_deg, music_db, color="#38bdf8", lw=1.8, label="MUSIC Super-Resolution Pseudospectrum")
    for ang in detected_angles:
        axs[0, 1].axvline(ang, color="#10b981", linestyle=":", lw=1.1)
    axs[0, 1].set_ylim(-35, 2)
    axs[0, 1].set_title(f"2. Super-Resolution AoA Bearing Lock (Max Error: {max(bearing_errors):.2f}°)", color="white", fontsize=10.5)
    axs[0, 1].set_xlabel("Azimuth Angle of Arrival — AoA (Degrees)", color="#94a3b8")
    axs[0, 1].set_ylabel("Normalized Spatial Spectrum (dB)", color="#94a3b8")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.0)

    # Panel 3: Zoomed Sub-Rayleigh Resolution (+5° to +26° showing +12.0° & +18.5° separation)
    zoom_mask = (scan_deg >= 5.0) & (scan_deg <= 26.0)
    axs[1, 0].plot(scan_deg[zoom_mask], bartlett_db[zoom_mask], color="#f59e0b", lw=1.5, linestyle="--", label="Bartlett Beamformer (Single Merged Lobe)")
    axs[1, 0].plot(scan_deg[zoom_mask], music_db[zoom_mask], color="#f43f5e", lw=2.0, label="MUSIC Dual-Emitter Split (+12.0° & +18.5°)")
    axs[1, 0].set_title("3. Sub-Rayleigh 6.5° Emitter Separation (+12.0° vs +18.5°)", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("Azimuth Angle (Degrees)", color="#94a3b8")
    axs[1, 0].set_ylabel("Normalized Spectrum (dB)", color="#94a3b8")
    axs[1, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 4: Inter-Element Phase Progression Across 8-Element ULA (Emitter A at -34.5°)
    sv_a = steering_vector(m_ant, -34.5, d_lam)
    phases_deg = np.degrees(np.unwrap(np.angle(sv_a)))
    axs[1, 1].plot(np.arange(1, m_ant + 1), phases_deg, color="#10b981", marker="o", ms=6, lw=1.8, label="Theoretical Phase Slope (-101.9°/element)")
    axs[1, 1].set_title("4. 8-Element Phase-Interferometer Wavefront Progression (-34.5°)", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("Antenna Element Index (1 – 8)", color="#94a3b8")
    axs[1, 1].set_ylabel("Unwrapped Carrier Phase (Degrees)", color="#94a3b8")
    axs[1, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    fig.suptitle("Signal Research Lab — 8-Element ULA Phase-Interferometer & MUSIC AoA Direction-Finding Engine", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "music_aoa_df_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "system": "8-Element ULA Phase-Interferometer & MUSIC Super-Resolution AoA DF Engine",
        "antenna_elements": m_ant,
        "snapshots": n_snap,
        "estimated_emitter_count": est_sources,
        "true_bearings_deg": true_angles,
        "detected_bearings_deg": detected_angles,
        "bearing_errors_deg": bearing_errors,
        "max_bearing_error_deg": max(bearing_errors),
    }
    (out_dir / "music_aoa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_music_aoa_direction_finding(), indent=2))
