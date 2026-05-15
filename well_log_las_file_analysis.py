"""Generated from Jupyter notebook: well_log_las_file_analysis

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

from welly import Project

p = Project.from_las("*.las")


# --- code cell ---

# !pip install welly  # Jupyter-only


# --- code cell ---

p.head()


# --- code cell ---

p


# --- code cell ---

X, _ = p.data_as_matrix(X_keys=keys, step=0.1, alias=alias)


# --- code cell ---

keys = ["Gamma"]


# --- code cell ---

alias = {"Gamma": ["GR"]}


# --- code cell ---

X


# --- code cell ---

import lasio

las = lasio.read("1050383876.las")

# las.to_csv('sample.csv')

df = las.df()


# --- code cell ---

# ! pip install lasio  # Jupyter-only


# --- code cell ---

import pandas as pd

df = pd.read_csv("sample.csv")


# --- code cell ---

df.tail()


# --- code cell ---

well_data["Well Name"] = well_data["Well Name"].astype("category")
well_features = well_data.drop(["Formation", "Well Name", "Depth"], axis=1)

X_unknown = scaler.transform(well_features)


# --- code cell ---

make_facies_log_plot(
    well_data[well_data["Well Name"] == "CRAWFORD"], facies_colors=facies_colors
)


# --- code cell ---

# Version with joblib

from sklearn.externals import joblib

# Save to file in the current working directory
joblib_file = "joblib_model.pkl"
joblib.dump(clf, joblib_file)

# Load from file
joblib_model = joblib.load(joblib_file)

# Calculate the accuracy and predictions
score = joblib_model.score(X_unknown, y_unknown)
print(f"Test score: {100 * score:.2f} %")
Ypredict = joblib_model.predict(X_unknown)


# --- code cell ---


def compare_facies_plot(logs, compadre, facies_colors):
    # make sure logs are sorted by depth
    logs = logs.sort_values(by="Depth")
    cmap_facies = colors.ListedColormap(
        facies_colors[0 : len(facies_colors)], "indexed"
    )

    ztop = logs.Depth.min()
    zbot = logs.Depth.max()

    cluster1 = np.repeat(np.expand_dims(logs["Facies"].values, 1), 100, 1)
    cluster2 = np.repeat(np.expand_dims(logs[compadre].values, 1), 100, 1)

    f, ax = plt.subplots(nrows=1, ncols=7, figsize=(9, 12))
    ax[0].plot(logs.GR, logs.Depth, "-g")
    ax[1].plot(logs.ILD_log10, logs.Depth, "-")
    ax[2].plot(logs.DeltaPHI, logs.Depth, "-", color="0.5")
    ax[3].plot(logs.PHIND, logs.Depth, "-", color="r")
    ax[4].plot(logs.PE, logs.Depth, "-", color="black")
    im1 = ax[5].imshow(
        cluster1, interpolation="none", aspect="auto", cmap=cmap_facies, vmin=1, vmax=9
    )
    im2 = ax[6].imshow(
        cluster2, interpolation="none", aspect="auto", cmap=cmap_facies, vmin=1, vmax=9
    )

    divider = make_axes_locatable(ax[6])
    cax = divider.append_axes("right", size="20%", pad=0.05)
    cbar = plt.colorbar(im2, cax=cax)
    cbar.set_label(
        (17 * " ").join(
            [" SS ", "CSiS", "FSiS", "SiSh", " MS ", " WS ", " D  ", " PS ", " BS "]
        )
    )
    cbar.set_ticks(range(0, 1))
    cbar.set_ticklabels("")

    for i in range(len(ax) - 2):
        ax[i].set_ylim(ztop, zbot)
        ax[i].invert_yaxis()
        ax[i].grid()
        ax[i].locator_params(axis="x", nbins=3)

    ax[0].set_xlabel("GR")
    ax[0].set_xlim(logs.GR.min(), logs.GR.max())
    ax[1].set_xlabel("ILD_log10")
    ax[1].set_xlim(logs.ILD_log10.min(), logs.ILD_log10.max())
    ax[2].set_xlabel("DeltaPHI")
    ax[2].set_xlim(logs.DeltaPHI.min(), logs.DeltaPHI.max())
    ax[3].set_xlabel("PHIND")
    ax[3].set_xlim(logs.PHIND.min(), logs.PHIND.max())
    ax[4].set_xlabel("PE")
    ax[4].set_xlim(logs.PE.min(), logs.PE.max())
    ax[5].set_xlabel("Facies")
    ax[6].set_xlabel(compadre)

    ax[1].set_yticklabels([])
    ax[2].set_yticklabels([])
    ax[3].set_yticklabels([])
    ax[4].set_yticklabels([])
    ax[5].set_yticklabels([])
    ax[5].set_xticklabels([])
    ax[6].set_xticklabels([])



def main():
    # --- code cell ---

    df.head()


    # --- code cell ---

    df.drop([0])


    # --- code cell ---

    df.rename({"DEPT": "Depth"}, axis=1, inplace=True)


    # --- code cell ---

    df.columns


    # --- code cell ---

    df.describe()


    # --- code cell ---

    train_df = pd.read_csv("training_data.csv")


    # --- code cell ---

    train_df.describe()


    # --- code cell ---

    df["ILD_log0"] = np.log(df["RILD"])


    # --- code cell ---

    import numpy as np


if __name__ == "__main__":
    main()
