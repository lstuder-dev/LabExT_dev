import numpy as np
import matplotlib.pyplot as plt
import csv
import re
from pathlib import Path


def csv_to_arrays(file_name):
    program_folder = Path(__file__).resolve().parent.parent / "SearchForPeak" / "PeakSearcherData" 

    powers = []
    left_coords = []
    right_coords = []

    csv_file = program_folder / f'{file_name}.csv'

    with open(csv_file, newline='') as csvfile:
        data = list(csv.reader(csvfile, delimiter=','))
        for i in range(1,len(data)):
            left_coords.append((float(data[i][0]), float(data[i][1])))
            right_coords.append((float(data[i][2]), float(data[i][3])))
            powers.append(float(data[i][4]))

    return left_coords, right_coords, powers

def plot_data(file_name):
    left_coords, _, p_dbm = csv_to_arrays(file_name)
    x = np.array([c[0] for c in left_coords])
    y = np.array([c[1] for c in left_coords])
    p = 10**(np.array(p_dbm)/10)
    tol = 0.01                               
    n = next((i for i in range(1, len(y)) if abs(y[i] - y[0]) > tol), len(y))
    return x[:n], p[:n]


# ---- parameters (all lengths in micrometres) ----
file_name = '261125_103048_coordinate search_1550_200um_detailed_ID55'
wavelength = 1.55          # 1550 nm
slit_width = 15.0          # 15 um
n_eff = 2.65                #n_eff for the waveguide mode
m = 1                       #order of the mode
Lambda = 0.610              #grating constant
n_clad = 1.48              #refractive index of cladding
n_air = 1               #refractive index of air
clad_theta_deg  = np.arcsin(((n_eff-(m*wavelength)/Lambda)/n_clad)) # angle of the incoming plane wave 
print(f'Cladding coupling angle is: {np.degrees(clad_theta_deg)} degrees.')
theta_deg = np.degrees(np.arcsin((n_clad/n_air)*np.sin(clad_theta_deg)))
print(f'Ideal coupling angle is: {theta_deg} degrees.')
distance  = 200  # where we look behind the slit

# ---- grating coupler: the emitted light gets weaker along x ----
# Light in the waveguide travels towards +x and enters the grating at x = -w/2.
# Every bit of grating sends some light up, so less is left for the next bit:
# emitted field ~ exp(-alpha * distance into the grating), emitted intensity ~ exp(-2 alpha * distance).
alpha = 0.05                # field decay constant in 1/um (0 = plain slit, uniform light)

# ---- simulation grid ----
L  = 400.0                 # width of the simulated window (big, so nothing wraps around)
dx = 0.05                  # grid step (much smaller than the wavelength)
x  = np.arange(-L/2, L/2, dx)
k  = 2*np.pi / wavelength

def field_after_slit(theta_deg, alpha_=None):
    # Light just above the grating: tilted plane wave, only over the grating,
    # and getting weaker along x because the waveguide runs out of light.
    a = alpha if alpha_ is None else alpha_
    theta = np.deg2rad(theta_deg)
    opening = np.abs(x) <= slit_width/2
    decay = np.exp(-a * (x + slit_width/2))
    return opening * decay * np.exp(1j * k * np.sin(theta) * x)

def propagate(E0, z):
    # Move the field E0 a distance z forward (angular spectrum method).
    kx = 2*np.pi * np.fft.fftfreq(x.size, d=dx)        # sideways spatial frequency of each plane wave
    kz = np.sqrt((k**2 - kx**2).astype(complex))       # forward part; imaginary -> wave dies out (evanescent)
    return np.fft.ifft(np.fft.fft(E0) * np.exp(1j * kz * z))

# ---- fiber parameters ----
fiber_mfd       = 10.4     # mode field diameter in um (SMF-28 at 1550 nm)
fiber_angle_deg = 14.0     # tilt of the fiber
w0 = fiber_mfd / 2

kx = 2*np.pi * np.fft.fftfreq(x.size, d=dx)

def fiber_mode(angle_deg, waist=w0):
    # Tilted Gaussian mode in a horizontal plane, waist (fiber tip) at x = 0 in that plane.
    a = np.deg2rad(angle_deg)
    travelling = np.abs(kx) < k                          # only waves that really travel
    phi = np.arcsin(np.clip(kx / k, -1, 1))             # direction of each plane wave
    A = np.where(travelling, np.exp(-(k * waist * np.sin(phi - a))**2 / 4), 0)   # Gaussian spread around the axis
    return np.fft.fftshift(np.fft.ifft(A))              # back to x, centred at x = 0

def coupling(E0, z, G):
    # Coupling efficiency for every sideways fiber position x0 at once (FFT correlation).
    Ez = propagate(E0, z)
    c = np.fft.ifft(np.fft.fft(Ez) * np.conj(np.fft.fft(np.fft.ifftshift(G))))
    return np.abs(c)**2 / (np.sum(np.abs(Ez)**2) * np.sum(np.abs(G)**2))   # eta[i] belongs to x0 = x[i]

G = fiber_mode(fiber_angle_deg)
print('check: mode with itself =', round(coupling(G, 0, G).max(), 4))

def best_position(E0, z, G):
    eta = coupling(E0, z, G)
    i = np.argmax(eta)
    return x[i], eta[i]


# model: only the lineshape matters, so no need for the emitted-fraction factor
eta = coupling(field_after_slit(theta_deg), distance, G)

# measured: first x sweep at fixed y
x_m, p_m = plot_data(file_name)

fig, ax = plt.subplots(figsize=(7, 4))

# align both on their own maximum, normalise to 0 dB there
ax.plot(x - x[np.argmax(eta)],
        10*np.log10(np.maximum(eta/eta.max(), 1e-12)),
        label=f'model (θ={theta_deg:.1f}°, z={distance} µm, α={alpha}/µm)')
ax.plot(-(x_m - x_m[np.argmax(p_m)]),
        10*np.log10(p_m/p_m.max()),
        'o-', label=f'measured ({file_name})')

ax.set_xlim(-40, 40)
ax.set_ylim(-35, 2)
ax.set_xlabel('fiber position relative to peak (µm)')
ax.set_ylabel('power relative to peak (dB)')
ax.set_title(f'fiber tilted {fiber_angle_deg}°')
ax.legend(fontsize=8)


plt.tight_layout()
output_folder = Path(__file__).resolve().parent / "comparison"
plt.savefig(output_folder / f"{file_name}.png")
plt.show()
