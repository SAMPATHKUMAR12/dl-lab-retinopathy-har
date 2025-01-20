import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gin

def plot_sequence(data, labels, activity_names, sequence_length, output_path):
    """
    Visualize the accelerometer and gyroscope signals with activity labels.

    Args:
        data (np.ndarray): Combined accelerometer and gyroscope data (shape: [sequence_length, 6]).
        labels (np.ndarray): Activity labels for each time step (shape: [sequence_length]).
        activity_names (list): List of activity names corresponding to label indices.
        sequence_length (int): Total length of the sequence.
    """
    time_steps = np.arange(sequence_length)
    print(time_steps)

    # Split the data into accelerometer and gyroscope signals
    acc_signals = data[:, :3]  # First 3 columns are accelerometer
    gyro_signals = data[:, 3:]  # Last 3 columns are gyroscope

    # Define a custom set of dark colors for activities
    dark_colors   = [
    "#ffffff",  # DOING_NOTHING (White)
    "#ff0000",  # WALKING (Red)
    "#ffa500",  # WALKING_UPSTAIRS (Orange)
    "#ffd700",  # WALKING_DOWNSTAIRS (Dark Yellow)
    "#90ee90",  # SITTING (Light Green)
    "#00FF00",  # STANDING (Dark Green)
    "#00FFFF",  # LAYING (Light Blue)
    "#0000ff",  # STAND_TO_SIT (Blue)
    "#0000FF",  # SIT_TO_STAND (Very Dark Blue)
    "#4b0082",  # SIT_TO_LIE (Dark Purple)
    "#808080",  # LIE_TO_SIT (Light Purple)
    "#ff1493",  # STAND_TO_LIE (Dark Pink)
    "#ff6347"   # LIE_TO_STAND (Light Red)
]

    activity_colors = {i: dark_colors[i % len(dark_colors)] for i in range(len(activity_names))}

    # # Create color map for activities
    unique_labels = np.unique(labels)

    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    fig.suptitle("Accelerometer and Gyroscope Signals with Activity Labels")

    # Plot accelerometer signals
    for i, color in enumerate(["blue", "orange", "green"]):
        ax1.plot(time_steps, acc_signals[:, i], color=color, label=f"Axis {i + 1}")
    ax1.set_title("Accelerometer")
    ax1.set_ylabel("Acceleration (m/s^2)")
    ax1.legend(loc="upper right")

    # Plot gyroscope signals
    for i, color in enumerate(["blue", "orange", "green"]):
        ax2.plot(time_steps, gyro_signals[:, i], color=color, label=f"Axis {i + 1}")
    ax2.set_title("Gyroscope")
    ax2.set_ylabel("Angular Velocity (rad/s)")
    ax2.legend(loc="upper right")

    # Highlight activity segments with colored background
    for idx, label in enumerate(unique_labels):
        mask = labels == label
        ax1.fill_between(time_steps, -2, 2, where=mask, color=activity_colors[label], alpha=0.3, transform=ax1.get_xaxis_transform())
        ax2.fill_between(time_steps, -8, 8, where=mask, color=activity_colors[label], alpha=0.3, transform=ax2.get_xaxis_transform())

    # Add color legend for activities
    patches = [mpatches.Patch(color=activity_colors[label], label=activity_names[label]) for label in unique_labels]
    ax2.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, title="Activities")

    ax2.set_xlabel("Time Steps")
    plt.tight_layout()

    # Save the plot if output_path is provided
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved at: {output_path}")

    plt.show()


@gin.configurable
def visualize_experiment(raw_data_dir, labels_file_path, exp_id, activity_names, output_path):
    """
    Load accelerometer, gyroscope data, and labels for a single experiment and visualize them.

    Args:
        raw_data_dir (str): Path to the raw data directory.
        labels_file_path (str): Path to the labels file.
        exp_id (int): Experiment ID to visualize.
        activity_names (list): List of activity names corresponding to label indices.
    """
    # Load labels
    labels = np.loadtxt(labels_file_path, dtype=int)

    # Extract data for the selected experiment
    experiment_labels = labels[labels[:, 0] == exp_id]
    if len(experiment_labels) == 0:
        print(f"No data found for experiment ID {exp_id}")
        return

    user_id = experiment_labels[0, 1]  # All rows should have the same user ID for the experiment
    print(user_id)
    acc_file = os.path.join(raw_data_dir, f"acc_exp{exp_id:02d}_user{user_id:02d}.txt")
    gyro_file = os.path.join(raw_data_dir, f"gyro_exp{exp_id:02d}_user{user_id:02d}.txt")

    if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
        print(f"Data files for experiment ID {exp_id} not found.")
        return

    # Load accelerometer and gyroscope data
    acc_data = np.loadtxt(acc_file)
    gyro_data = np.loadtxt(gyro_file)

    # Combine accelerometer and gyroscope data into 6 channels
    data = np.hstack((acc_data, gyro_data))

    # Create labels for each time step
    sequence_length = data.shape[0]
    labels_sequence = np.zeros(sequence_length, dtype=int)
    for _, _, activity, start, end in experiment_labels:
        labels_sequence[start - 1:end] = activity

    # Plot the sequence
    plot_sequence(data, labels_sequence, activity_names, sequence_length, output_path)






