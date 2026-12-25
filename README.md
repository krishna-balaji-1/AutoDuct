# AutoDuct | Automated Cooling Duct Design

A Python-based CAD tool that routes a hollow cooling duct around obstacles and generates a watertight mesh from the inlet and outlet profiles.

![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Geometry-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualisation-11557C?style=for-the-badge)
![CAD](https://img.shields.io/badge/CAD-Automation-red?style=for-the-badge)

---

## Overview

[Project Report (PDF)](docs/AutoDuct_Project_Report.pdf) | [Course Presentation (PowerPoint)](docs/AutoDuct_presentation.pptx)

We developed AutoDuct as a team project for **Foundations of CAD Graphics and Geometry (ME2091M)** as part of the CAD and Automation minor at **IIT Guwahati**.

In the battery cooling assembly, the duct has to pass between the pedal box, steering column and ECU. Moving any of these components can change the route even if the inlet and outlet stay in the same positions.

With AutoDuct, we can update the component positions and regenerate the duct. The program checks whether the new route clears the obstacles and satisfies the minimum bend radius before reporting the dimensions of the final mesh.

<p align="center">
  <img src="examples/battery-cooling/battery_cooling_report.png" alt="Battery cooling duct routed around the pedal box, steering column and ECU" width="850">
</p>

---

## Objectives

- Generate a smooth centre-line between two openings with specified positions and orientations
- Maintain clearance from surrounding components while limiting the curvature of the duct
- Connect different inlet and outlet profiles with a continuous hollow section
- Verify the generated geometry and export it in STL and OBJ formats

---

## Technologies Used

- Python and NumPy for B-spline evaluation, routing and mesh generation
- Matplotlib for 3D visualisation and section plots
- Tkinter for the desktop interface

---

## Design Methodology

### 1. B-Spline Routing

The inlet and outlet directions define how the duct enters and leaves the assembly. The router adjusts the intermediate control points of a B-spline to clear obstacles and avoid sharp bends.

For a centre-line $\mathbf{C}(u)$, the local radius of curvature is

$$
R(u) = \frac{\|\mathbf{C}'(u)\|^3}{\|\mathbf{C}'(u) \times \mathbf{C}''(u)\|}
$$

The battery duct uses a minimum bend factor of 1.5. With a maximum profile dimension of 120 mm, the required minimum bend radius is **180 mm**.

### 2. Sweep and Loft

A rotation-minimising frame carries the cross-section along the centre-line. The program gradually adjusts the orientation to match the outlet and interpolates between corresponding points on the two profiles.

For the battery duct, a 120 × 50 mm rounded rectangle transitions into a 76 mm diameter circle. The brake duct also changes section, but its outlet faces 90° away from the inlet direction.

### 3. Mesh Generation and Verification

The program connects adjacent rings of points to form the inner and outer walls. It joins the walls around each opening, leaving the flow passage open.

The mesh checks cover edge pairing, Euler characteristic, facet orientation and degenerate triangles. Four additional checks cover obstacle clearance, bend radius, diffuser half-angle and wall thickness.

---

## Repository Structure

| File | Description |
| --- | --- |
| [autoduct.py](autoduct.py) | Geometry algorithms, desktop interface, command-line tools and verification suite |
| [requirements.txt](requirements.txt) | Python dependencies |
| [battery-cooling](examples/battery-cooling/) | Battery duct configuration, models and reports |
| [brake-cooling](examples/brake-cooling/) | Brake duct configuration, models and reports |
| [AutoDuct_Project_Report.pdf](docs/AutoDuct_Project_Report.pdf) | Project report |
| [AutoDuct_presentation.pptx](docs/AutoDuct_presentation.pptx) | Course presentation |

---

## Getting Started

### Desktop Interface

Install Python 3 with Tkinter and run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python autoduct.py
```

### Generate the Example Ducts

```bash
python autoduct.py --scenario battery_cooling --out results/battery
python autoduct.py --scenario brake_cooling --out results/brake
```

### Change the Outlet Position

Copy the [battery cooling configuration](examples/battery-cooling/battery_cooling_config.json) to `my_duct.json` in the repository root. Change `outlet.pos` from `[950, 180, 260]` to `[950, 180, 340]` to raise the outlet by 80 mm.

```bash
python autoduct.py --config my_duct.json --out results/raised
```

Compare the clearance and minimum bend radius in the two battery duct reports. The program exports the mesh even if a geometry check fails and returns exit code 2 in that case.

---

## Results

### Battery and Brake Cooling Ducts

<p align="center">
  <img src="examples/brake-cooling/brake_cooling_report.png" alt="Brake cooling duct with a 90-degree change in direction and its geometry checks" width="850">
</p>

| Parameter | Battery Cooling | Brake Cooling |
| --- | ---: | ---: |
| Centre-line length | 983.6 mm | 492.2 mm |
| Required clearance | 5 mm | 5 mm |
| Minimum clearance achieved | 19.05 mm | 12.60 mm |
| Required bend radius | 180 mm | 105 mm |
| Minimum bend radius achieved | 185.5 mm | 126.6 mm |
| Wall thickness | 1.6 mm | 1.6 mm |
| Triangular facets | 37,120 | 20,448 |
| Checks passed | [8/8](examples/battery-cooling/battery_cooling_report.txt) | [8/8](examples/brake-cooling/brake_cooling_report.txt) |
| 3D model | [Battery STL](examples/battery-cooling/battery_cooling_binary.stl) | [Brake STL](examples/brake-cooling/brake_cooling_binary.stl) |

### Observation

The battery duct cleared the nearest obstacle by 19.05 mm, almost four times the required gap. Its tightest bend had only 5.5 mm to spare above the required radius. For the brake duct, the corresponding bend radius margin was 21.6 mm despite the 90° change in direction.

The verification suite passed **54 out of 54 checks**, including STL export and readback, regeneration after moving the outlet and detection of an infeasible route.

```bash
python autoduct.py --selftest
```

These checks establish geometric feasibility for the two examples. Pressure drop and cooling performance remain untested.

---

## Future Improvements

- Compare pressure drop across alternative routes using CFD
- Import component geometry from CAD assemblies to replace simplified obstacle shapes
- Compare the generated dimensions with measurements from a 3D-printed duct

---

