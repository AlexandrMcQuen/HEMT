# README – MATLAB Script for HEMT Data Processing and Modeling
Salim DAHMANI, Laboratoire Ampère
salim.dahmani@insa-lyon.fr
07/11/2025

## Introduction

This project has been made using MATLAB to process electrical measurement data from HEMTs (High Electron Mobility Transistors) and to create models and a
`.lib` library file to be used for simulation. The main script (`mainScript.m`) runs the workflow, and the various tasks in the workflow are handled in a
set of functions that process, plot, fit, and create models from the data.

Tested on:  
- Windows 11 : RAM 16Go. Processeur 11th Gen Intel(R) Core(TM) i5-1145G7 @ 2.60GHz
- MATLAB 2025b
- LTSpice 24.0.9

### Required MATLAB Toolboxes

Before running the scripts, make sure the following MATLAB toolboxes are installed. You can check this using the command:

```matlab
ver
```

Ensure that the following toolboxes are listed:

* MATLAB                                                
* Global Optimization Toolbox                           
* Optimization Toolbox                                  
* Symbolic Math Toolbox                                 

These toolboxes are necessary for data processing, fitting, and model generation. They can be installed via MATLAB using 
Home -> Add-Ons -> Manage Add-Ons.

## Selecting a Component

At the start of the main script you will be able to choose which component you wish to process.

This will allow the correct data folder structure, and model generation procedure for the component type.

A specific data format (data files and folder structure) is assumed so the various characterization files can be retrieved and processed. 
This, together with the measurement procedure, is described in document "Characterization_flowchart.pdf".


## Main Script

The main script will accomplish the following:

1. Load the selected component's measurement data.
2. Call the processing and fitting functions listed below.
3. Plot the transfer, output, and capacitance characteristics.
4. Fit model parameters to each characteristic.
5. Create a `.lib` file with fitted model parameters and convergence resistors.

## Functions

The project has nine functions that are used in the main script:

1. fileNames – Handle and store file paths and names of the selected component.

2. idVgs – Processes and plots Ids-Vgs characteristics. It captures the full current range by combining pulsed and continuous measurements for 
accurate representation.

3. idVds – Processes and plots Ids-Vds characteristics. Continuous measurements in the blocking state and pulsed measurements in the conducting 
state are combined to fully represent the device behavior.

4. idVsd – Processes and plots Isd-Vsd characteristics. Only pulsed measurements are used for precise characterization.

5. idVgsFitting – Fit the Ids–Vgs curve to obtain the threshold voltage and transconductance parameters.

6. idVdsFitting – Fit the Ids-Vds curve with an adapted model to provide optimal output characteristic parameters.

7. IdVsdFitting – Fit the Isd-Vsd curve with an adapted model to provide optimal reverse characteristic parameters.

8. cVds – Process capacitance vs Vds scanning with appropriate models for accurate extraction.

9. capacitancesFitting – Fit to capacitance data with optimized models for parameter extraction.

## Library Generation

After processing and fitting:

* The script generates a `.lib` file based on the fitted parameters.
* Additional convergence resistors are added to all components to prevent floating nodes.
* The generation date and processing time is recorded.

## How to Use

1. Run `Scripts --> mainScript.m`.
2. Choose a component in the dialog.
3. Wait for data processing and fitting.
4. The `.lib` and plots will be saved in `data/`.
