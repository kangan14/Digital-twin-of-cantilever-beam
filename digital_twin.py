import time
import serial
import re
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from matplotlib import cm
from matplotlib.colors import Normalize

# ============================================================
# 1. SERIAL SETTINGS
# ============================================================

COM_PORT = "COM6"       # check Device Manager > Ports (COM & LPT) for the real port
BAUD_RATE = 9600

# ============================================================
# 2. REAL BEAM DIMENSIONS (mm)
# ============================================================

BEAM_LENGTH = 600.0      # mm
BEAM_WIDTH = 25.0        # mm
BEAM_THICKNESS = 1.0     # mm

# ============================================================
# 3. VISUAL SCALE
#
# Set to 1.0 for true 1:1 physical representation.
# ============================================================

VISUAL_SCALE = 1.0

# ============================================================
# 4. CONNECT TO SENSOR (OPTIONAL - falls back to simulation)
# ============================================================

try:
    ser = serial.Serial(
        port=COM_PORT,
        baudrate=BAUD_RATE,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.01,
        xonxoff=False,
        rtscts=False,
        dsrdtr=False
    )

    print("-----------------------------------------")
    print("        DIGITAL TWIN STARTED")
    print("-----------------------------------------")
    print("COM PORT :", COM_PORT)
    print("BAUD RATE:", BAUD_RATE)
    print("LVDT     : CHANNEL L06")
    print("-----------------------------------------")
    print("Waiting for sensor data...\n")

except Exception as e:
    print("WARNING: could not open", COM_PORT, "-", e)
    print("Running in SIMULATION mode (fake deflection, 0 to 12 mm).")
    ser = None

# ============================================================
# 5. GLOBAL VARIABLES
# ============================================================

serial_buffer = ""
actual_deflection = 0.0
running = True

# ============================================================
# 6. READ L06 FROM SERIAL DATA (or simulate)
# ============================================================

def read_l06():
    global serial_buffer
    global actual_deflection

    # Simulation mode: slow sine wave between 0 and 12 mm
    if ser is None:
        actual_deflection = 6.0 + 6.0 * np.sin(time.time() / 2.0)
        return

    try:
        if ser.in_waiting > 0:
            data = ser.read(ser.in_waiting)
            text = data.decode("ascii", errors="ignore")
            serial_buffer += text

        pattern = r"L06\s*=\s*([+-]?\d+(?:\.\d+)?)\s*mm"
        values = re.findall(pattern, serial_buffer, re.IGNORECASE)

        if values:
            new_value = float(values[-1])
            if new_value != actual_deflection:
                actual_deflection = new_value
                print(f"L06 = {actual_deflection:.3f} mm")

        # Keep buffer manageable
        if len(serial_buffer) > 5000:
            serial_buffer = serial_buffer[-2500:]

    except Exception as e:
        print("Sensor reading error:", e)

# ============================================================
# 7. CREATE 3D WINDOW & COLORBAR AXES
# ============================================================

# Use constrained_layout to manage colorbar space
fig = plt.figure(figsize=(15, 9), constrained_layout=True)
ax = fig.add_subplot(111, projection="3d")

# Create a special axis on the left for the colorbar (FEM style)
colorbar_axes = fig.add_axes([0.05, 0.25, 0.02, 0.5])
colorbar_obj = None  # Variable to store the colorbar reference

# Initialize the Jet colormap and a temporary ScalarMappable
# (matplotlib.colormaps replaces cm.get_cmap, which was removed in newer matplotlib)
cmap = matplotlib.colormaps["jet"]
norm = Normalize(vmin=0, vmax=20)  # Initialize with placeholder range
sm = cm.ScalarMappable(norm=norm, cmap=cmap)

# ============================================================
# 8. DRAW COLOR-CODED CANTILEVER BEAM
# ============================================================

def draw_beam(sensor_deflection):
    global colorbar_obj
    ax.clear()

    # ax.clear() does not remove the extra colorbar axes, so remove them
    # and create a fresh one every frame.
    for xax in fig.get_axes():
        if xax != ax and xax != button_area:
            xax.remove()

    colorbar_axes = fig.add_axes([0.05, 0.25, 0.02, 0.5])

    # Calculate actual visual deflection (1:1 with scale 1.0)
    visual_deflection = abs(sensor_deflection) * VISUAL_SCALE

    # Define a minimum range to prevent issues when deflection is 0
    if visual_deflection < 1e-3:
        visual_range = 10.0
    else:
        visual_range = max(visual_deflection, 10.0)

    # Update color mapping range (vmin: Fixed End (Blue), vmax: Tip Deflection (Red))
    sm.set_norm(Normalize(vmin=0, vmax=visual_range))

    # X Coordinates along beam length (0 -> Fixed end, BEAM_LENGTH -> Free end)
    num_x_points = 250
    x = np.linspace(0, BEAM_LENGTH, num_x_points)
    s = x / BEAM_LENGTH  # Normalized position [0, 1]

    # Standard Cantilever Cubic Bending Curve:
    # At s = 0 (Fixed end): displacement = 0, slope = 0
    # At s = 1 (Free end) : displacement = 1.0
    shape = s**2 * (3.0 - 2.0 * s)

    # Downward vertical displacement along -Z axis
    z_center = -(abs(sensor_deflection)) * shape

    # Y Coordinates (Width: -WIDTH/2 to +WIDTH/2)
    y_left = np.full(len(x), -BEAM_WIDTH / 2)
    y_right = np.full(len(x), BEAM_WIDTH / 2)

    # Z Coordinates (Vertical Deflection combined with Beam Thickness)
    z_bottom = z_center - (BEAM_THICKNESS / 2)
    z_top = z_center + (BEAM_THICKNESS / 2)

    # --- COLOR MAPPING ---
    abs_displacement = np.abs(z_center)
    facecolors = sm.to_rgba(abs_displacement)

    # --- TOP SURFACE (Color-Coded) ---
    ax.plot_surface(
        np.array([x, x]),
        np.array([y_left, y_right]),
        np.array([z_top, z_top]),
        facecolors=np.array([facecolors, facecolors]),
        shade=False,
        alpha=0.9
    )

    # --- BOTTOM SURFACE (Color-Coded) ---
    ax.plot_surface(
        np.array([x, x]),
        np.array([y_left, y_right]),
        np.array([z_bottom, z_bottom]),
        facecolors=np.array([facecolors, facecolors]),
        shade=False,
        alpha=0.9
    )

    # --- SIDE SURFACES ---
    side_colors = facecolors

    # --- LEFT SIDE SURFACE ---
    ax.plot_surface(
        np.array([x, x]),
        np.array([y_left, y_left]),
        np.array([z_bottom, z_top]),
        facecolors=np.array([side_colors, side_colors]),
        shade=False,
        alpha=0.9
    )

    # --- RIGHT SIDE SURFACE ---
    ax.plot_surface(
        np.array([x, x]),
        np.array([y_right, y_right]),
        np.array([z_bottom, z_top]),
        facecolors=np.array([side_colors, side_colors]),
        shade=False,
        alpha=0.9
    )

    # --- BEAM OUTLINE EDGES (Black) ---
    ax.plot(x, y_left, z_bottom, color='black', linewidth=1)
    ax.plot(x, y_right, z_bottom, color='black', linewidth=1)
    ax.plot(x, y_left, z_top, color='black', linewidth=1)
    ax.plot(x, y_right, z_top, color='black', linewidth=1)

    # --- FIXED WALL BOUNDARY AT X = 0 (Simplified) ---
    wall_y = np.linspace(-BEAM_WIDTH * 1.5, BEAM_WIDTH * 1.5, 2)
    wall_z = np.linspace(-40, 15, 2)
    WY, WZ = np.meshgrid(wall_y, wall_z)
    WX = np.zeros_like(WY)
    ax.plot_surface(WX, WY, WZ, alpha=0.3, color='gray', shade=False)

    # --- FEM-STYLE COLORBAR (Dynamic) ---
    cbar_title = "Displacement\nVector (Abs, mm)"
    colorbar_obj = fig.colorbar(sm, cax=colorbar_axes)
    colorbar_axes.set_title(cbar_title, fontsize=12, pad=15)
    colorbar_axes.tick_params(labelsize=10)
    colorbar_axes.yaxis.set_major_formatter(plt.FormatStrFormatter('+%1.3e'))

    # --- TIP DEFLECTION LINE & LABEL ---
    free_end_z = -abs(sensor_deflection)
    ax.plot(
        [BEAM_LENGTH, BEAM_LENGTH],
        [0, 0],
        [0, free_end_z],
        color='red',
        linestyle="--",
        linewidth=2
    )
    ax.scatter([BEAM_LENGTH], [0], [free_end_z], color='red', s=80, zorder=5)

    # --- ONSCREEN DASHBOARD METRICS ---
    mode_label = "SIMULATION" if ser is None else "LIVE SENSOR"
    ax.text2D(0.02, 0.95, f"REAL-TIME DIGITAL TWIN CONTOUR PLOT [{mode_label}]",
              transform=ax.transAxes, fontsize=16, fontweight='bold')
    ax.text2D(0.02, 0.90, f"Actual LVDT L06 = {sensor_deflection:.3f} mm",
              transform=ax.transAxes, fontsize=14, color='black')
    ax.text2D(0.02, 0.80, "FIXED END (X=0): Blue (0 mm) | FREE END (X=600): Red (-Max Z)",
              transform=ax.transAxes, fontsize=11, color='dimgray')

    # --- DYNAMIC AXES BOUNDS ---
    max_visual_def = max(abs(visual_deflection), 10.0)
    z_limit_buffer = 15.0

    ax.set_xlim(0, BEAM_LENGTH)
    ax.set_ylim(-BEAM_WIDTH * 2.0, BEAM_WIDTH * 2.0)
    ax.set_zlim(-(max_visual_def + z_limit_buffer), z_limit_buffer)

    # --- LABELS & PERSPECTIVE ---
    ax.set_xlabel("Length X (mm)")
    ax.set_ylabel("Width Y (mm)")
    ax.set_zlabel("Vertical Deflection Z (mm)")
    ax.set_title("Cantilever Beam Deflection Contour")

    ax.view_init(elev=22, azim=-65)
    ax.grid(True)

# ============================================================
# 9. STOP FUNCTION
# ============================================================

def stop_program(event):
    global running
    running = False

    print("\n-----------------------------------------")
    print("Stopping digital twin...")
    print("-----------------------------------------")

    try:
        animation.event_source.stop()
    except Exception:
        pass

    try:
        if ser is not None and ser.is_open:
            ser.close()
    except Exception:
        pass

    plt.close(fig)

# ============================================================
# 10. STOP BUTTON UI
# ============================================================

button_area = plt.axes([0.85, 0.02, 0.10, 0.05])
stop_button = Button(button_area, "STOP")
stop_button.on_clicked(stop_program)

# ============================================================
# 11. REAL-TIME UPDATE LOOP
# ============================================================

def update(frame):
    if not running:
        return

    read_l06()
    draw_beam(actual_deflection)

# ============================================================
# 12. START ANIMATION ENGINE
# ============================================================

animation = FuncAnimation(
    fig,
    update,
    interval=50,
    cache_frame_data=False
)

# ============================================================
# 13. RENDER WINDOW
# ============================================================

plt.show()

# ============================================================
# 14. CLEANUP ON CLOSE
# ============================================================

try:
    if ser is not None and ser.is_open:
        ser.close()
except Exception:
    pass

print("Digital twin stopped.")