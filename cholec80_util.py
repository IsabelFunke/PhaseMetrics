import os
import numpy as np
import csv

CHECK_VIDEO_LENGTHS = False
# optional -- uncomment if you want to run get_targets with check_video_lengths=True
# import cv2
# CHECK_VIDEO_LENGTHS = True


class Cholec80:
    """Define properties of the Cholec80 dataset."""

    fps = 25
    file_extension = ".mp4"

    num_phases = 7
    """Number of surgical phases."""

    phase_map = dict()
    phase_map['Preparation'] = 0
    phase_map['CalotTriangleDissection'] = 1
    phase_map['ClippingCutting'] = 2
    phase_map['GallbladderDissection'] = 3
    phase_map['GallbladderPackaging'] = 4
    phase_map['CleaningCoagulation'] = 5
    phase_map['GallbladderRetraction'] = 6

    phase_labels = list(range(num_phases))


def get_datasplit(datasplit):
    if datasplit == "40-40":
        split = {
            'train': ["{:02d}".format(i) for i in range(1, 41)],
            'val': [],
            'test': ["{:02d}".format(i) for i in range(41, 81)]
        }
    elif datasplit == "32-8-40":
        split = {
            'train': ["{:02d}".format(i) for i in range(1, 33)],
            'val': ["{:02d}".format(i) for i in range(33, 41)],
            'test': ["{:02d}".format(i) for i in range(41, 81)]
        }
    elif datasplit == "40-8-32":
        split = {
            'train': ["{:02d}".format(i) for i in range(1, 41)],
            'val': ["{:02d}".format(i) for i in range(41, 49)],
            'test': ["{:02d}".format(i) for i in range(49, 81)]
        }
    elif datasplit == "40-20-20":
        split = {
            'train': ["{:02d}".format(i) for i in range(1, 41)],
            'val': ["{:02d}".format(i) for i in range(41, 61)],
            'test': ["{:02d}".format(i) for i in range(61, 81)]
        }
    else:
        raise ValueError("Unknown datasplit '{}'".format(datasplit))

    return split


def get_targets(video_ids, data_root, fps=1, check_video_lengths=CHECK_VIDEO_LENGTHS):
    assert (fps <= Cholec80.fps and Cholec80.fps % fps == 0)
    video_step = Cholec80.fps // fps

    targets = dict()
    for video_id in video_ids:
        anno_labels = []
        f = open(os.path.join(data_root, "phase_annotations", "video{}-phase.txt".format(video_id)), "r")
        reader = csv.reader(f, delimiter='\t')
        next(reader, None)  # skip first row
        for row in reader:
            anno_labels.append(Cholec80.phase_map[row[1]])
        f.close()

        if check_video_lengths:
            video_file = "video{}".format(video_id) + Cholec80.file_extension
            cap = cv2.VideoCapture(os.path.join(data_root, "videos", video_file))
            video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if video_frames < len(anno_labels):
                print("video {}: found annotations for {} frames, but video contains only {} frames!".
                      format(video_id, len(anno_labels), video_frames))
                anno_labels = anno_labels[:video_frames]

        targets[video_id] = anno_labels[::video_step]

    return targets


def get_phase_segments(y_true):
    """ Compute sequence of phases and their start/end times in video annotation 'y_true'."""
    if isinstance(y_true, list):
        y_true = np.asarray(y_true)
    assert (y_true.ndim == 1)
    phase_labels = []
    phase_borders = []
    current_phase = -1
    for i in range(len(y_true)):
        phase = y_true[i]
        if phase != current_phase:  # beginning of next phase
            phase_labels.append(phase)
            phase_borders.append(i)
            current_phase = phase
    phase_borders.append(i + 1)

    return phase_labels, phase_borders
