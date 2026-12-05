# PUSL3123 Assessment 1 – CIFAR-10 Set Exercises

This ZIP contains the four Jupyter Notebooks, their shared Python helper module,
Python package requirements, and original saved metrics, tables, and figure outputs.

## Requirements
- Python  3.12 (used in the original experiment environment)
- Internet connection to download CIFAR-10 automatically the first time it runs
- Install dependencies from requirements.txt. For a standard Python environment:
    python -m pip install -r requirements.txt
  Consult https://pytorch.org/get-started/locally/ if a specific CPU/GPU build is required.

## How to reproduce
1. Extract this ZIP, retaining its folder structure.
2. Open a terminal in the `submit_folder` directory (with `common.py`).
3. Install dependencies using the command above.
4. Start JupyterLab: `jupyter lab`.
5. Open and run the notebooks IN ORDER:
   - Exercise1_MLP.ipynb
   - Exercise2_CNN.ipynb
   - Exercise3_Regularisation.ipynb
   - Exercise4_Width_Depth.ipynb
6. Leave `common.py` in the same directory as the notebooks. They import it.

The CIFAR-10 dataset is downloaded by torchvision.datasets.CIFAR10(download=True)
into `data/` on first run; it is NOT included here to reduce the ZIP file size.

The experiments recreate model checkpoints in `results/models/`; original `.pt`
weights are NOT included because they are large and the code trains/saves them.
The 31 original figures, 25 CSV result tables and 21 JSON result/metric files
are included as evidence of the completed experiments. Notebook outputs also
contain charts/results. Model training may require substantial runtime, especially
on a CPU. Do not treat stored metrics as newly reproduced results until notebooks
have been executed in a compatible environment.

Original reported settings are stored in `common.py` (seed 42, 40 epochs, 
batch size 128 and learning rate 0.001). Notebook 2 uses Exercise 1 results;
Notebook 3 uses Exercise 2 results; Notebook 4 uses Exercise 2 results. Run
notebooks in the listed order when rebuilding the results from scratch.

A separate PDF Experimental Report, including individual contributions,
references and any required AI-use declaration, must be submitted separately
through the module's submission area.
