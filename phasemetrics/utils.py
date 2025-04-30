import os
import numpy as np
import csv


class EvalData:
    video_fps = None
    video_file_extension = None

    num_phases = None
    phase_labels = None

    @classmethod
    def get_datasplit(cls, datasplit):
        raise NotImplementedError

    @classmethod
    def get_targets(cls, video_ids, data_root, fps=1):
        raise NotImplementedError

    @staticmethod
    def get_dataset(name):
        if name.lower() == "cholec80":
            return Cholec80
        elif name.lower() == "autolaparo":
            return AutoLaparo
        elif name.lower().replace('-', '') == "sarrarp50":
            return SAR_RARP50
        elif "multibypass140" in name.lower() and "steps" in name.lower():
            return MultiBypass140Steps
        elif "multibypass140" in name.lower() and "phases" in name.lower():
            return MultiBypass140Phases
        else:
            raise ValueError("Unknown evaluation dataset '{}'.".format(name))


class Cholec80(EvalData):
    video_fps = 25
    video_file_extension = ".mp4"
    num_phases = 7
    phase_labels = list(range(num_phases))

    phase_map = dict()
    phase_map['Preparation'] = 0
    phase_map['CalotTriangleDissection'] = 1
    phase_map['ClippingCutting'] = 2
    phase_map['GallbladderDissection'] = 3
    phase_map['GallbladderPackaging'] = 4
    phase_map['CleaningCoagulation'] = 5
    phase_map['GallbladderRetraction'] = 6

    @classmethod
    def get_datasplit(cls, datasplit):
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

    @classmethod
    def get_targets(cls, video_ids, data_root, fps=1):
        assert (fps <= cls.video_fps and cls.video_fps % fps == 0)
        video_step = cls.video_fps // fps

        targets = dict()
        for video_id in video_ids:
            anno_labels = []
            f = open(os.path.join(data_root, "phase_annotations", "video{}-phase.txt".format(video_id)), "r")
            reader = csv.reader(f, delimiter='\t')
            next(reader, None)  # skip first row
            for row in reader:
                anno_labels.append(cls.phase_map[row[1]])
            f.close()

            targets[video_id] = anno_labels[::video_step]

        return targets


class AutoLaparo(EvalData):
    video_fps = 25
    video_file_extension = ".mp4"
    num_phases = 7
    phase_labels = list(range(num_phases))

    phase_map = dict()
    phase_map['1'] = 0
    phase_map['2'] = 1
    phase_map['3'] = 2
    phase_map['4'] = 3
    phase_map['5'] = 4
    phase_map['6'] = 5
    phase_map['7'] = 6

    @classmethod
    def get_datasplit(cls, datasplit):
        if datasplit == "10-4-7":
            split = {
                'train': ["{:02d}".format(i) for i in range(1, 11)],
                'val': ["{:02d}".format(i) for i in range(11, 15)],
                'test': ["{:02d}".format(i) for i in range(15, 22)]
            }
        elif datasplit == "14-7":
            split = {
                'train': ["{:02d}".format(i) for i in range(1, 15)],
                'val': [],
                'test': ["{:02d}".format(i) for i in range(15, 22)]
            }
        else:
            raise ValueError("Unknown datasplit '{}'".format(datasplit))

        return split

    @classmethod
    def get_targets(cls, video_ids, data_root, fps=1):
        assert (fps == 1), "Phase annotations available only at 1 fps"

        targets = dict()
        for video_id in video_ids:
            anno_labels = []
            f = open(os.path.join(data_root, "labels", "label_{}.txt".format(video_id)), "r")
            reader = csv.reader(f, delimiter='\t')
            next(reader, None)  # skip first row
            for row in reader:
                anno_labels.append(cls.phase_map[row[1]])
            f.close()

            targets[video_id] = anno_labels

        return targets


class SAR_RARP50(EvalData):
    video_fps = 60
    anno_fps = 10
    num_phases = 8
    phase_labels = list(range(num_phases))

    phase_map = dict()
    phase_map['0'] = 0
    phase_map['1'] = 1
    phase_map['2'] = 2
    phase_map['3'] = 3
    phase_map['4'] = 4
    phase_map['5'] = 5
    phase_map['6'] = 6
    phase_map['7'] = 7

    @classmethod
    def get_datasplit(cls, datasplit):
        if datasplit == "35-5-10":
            split = {
                'train': ["{:02d}".format(i) for i in range(1, 36)],
                'val': ["{:02d}".format(i) for i in range(36, 41)],
                'test': ["{:02d}".format(i) for i in range(41, 51)]
            }
        else:
            raise ValueError("Unknown datasplit '{}'".format(datasplit))

        return split

    @classmethod
    def get_targets(cls, video_ids, data_root, fps=10):
        assert (fps <= cls.anno_fps and cls.anno_fps % fps == 0)
        anno_step = cls.anno_fps // fps

        targets = dict()
        for video_id in video_ids:
            anno_labels = []
            f = open(os.path.join(data_root, "video_{}".format(video_id), "action_discrete.txt"), "r")
            reader = csv.reader(f, delimiter=',')
            for row in reader:
                anno_labels.append(cls.phase_map[row[1]])
            f.close()

            targets[video_id] = anno_labels[::anno_step]

        return targets


class MultiBypass140Steps(EvalData):
    video_fps = 25
    video_file_extension = ".mp4"
    num_phases = 46
    phase_labels = list(range(num_phases))

    phase_map = dict({str(i): i for i in phase_labels})
    phase_map['-1'] = -1
    phase_map['38'] = -1  # annotated in only one video

    @classmethod
    def get_datasplit(cls, datasplit):
        split = None
        if datasplit.startswith("camma_"):
            try:
                split_id = int(datasplit.split("camma_")[-1])
            except:
                split_id = None
            if (split_id is not None) and (0 <= split_id < 5):
                # as defined at https://github.com/CAMMA-public/MultiBypass140
                if split_id == 0:
                    split = {
                        'test': [
                            'BBP02', 'BBP04', 'BBP10', 'BBP11', 'BBP16', 'BBP20', 'BBP21', 'BBP29', 'BBP32', 'BBP33',
                            'BBP34', 'BBP37', 'BBP39', 'BBP45', 'BBP54', 'BBP55', 'BBP58', 'BBP62', 'BBP66', 'BBP70',
                            'SBP02', 'SBP06', 'SBP12', 'SBP13', 'SBP16', 'SBP21', 'SBP24', 'SBP25', 'SBP26', 'SBP30',
                            'SBP32', 'SBP38', 'SBP46', 'SBP51', 'SBP52', 'SBP58', 'SBP59', 'SBP66', 'SBP68', 'SBP70'
                        ],
                        'train': [
                            'BBP01', 'BBP05', 'BBP06', 'BBP07', 'BBP08', 'BBP09', 'BBP13', 'BBP14', 'BBP15', 'BBP18',
                            'BBP19', 'BBP22', 'BBP23', 'BBP24', 'BBP26', 'BBP30', 'BBP31', 'BBP36', 'BBP38', 'BBP40',
                            'BBP41', 'BBP42', 'BBP43', 'BBP44', 'BBP46', 'BBP47', 'BBP48', 'BBP50', 'BBP51', 'BBP52',
                            'BBP53', 'BBP57', 'BBP59', 'BBP60', 'BBP61', 'BBP63', 'BBP64', 'BBP65', 'BBP67', 'BBP68',
                            'SBP01', 'SBP03', 'SBP04', 'SBP05', 'SBP07', 'SBP08', 'SBP10', 'SBP11', 'SBP14', 'SBP15',
                            'SBP17', 'SBP18', 'SBP19', 'SBP22', 'SBP23', 'SBP27', 'SBP28', 'SBP29', 'SBP34', 'SBP35',
                            'SBP36', 'SBP37', 'SBP39', 'SBP40', 'SBP42', 'SBP44', 'SBP45', 'SBP47', 'SBP48', 'SBP49',
                            'SBP53', 'SBP54', 'SBP56', 'SBP57', 'SBP62', 'SBP63', 'SBP64', 'SBP65', 'SBP67', 'SBP69'
                        ],
                        'val': [
                            'BBP03', 'BBP12', 'BBP17', 'BBP25', 'BBP27', 'BBP28', 'BBP35', 'BBP49', 'BBP56', 'BBP69',
                            'SBP09', 'SBP20', 'SBP31', 'SBP33', 'SBP41', 'SBP43', 'SBP50', 'SBP55', 'SBP60', 'SBP61'
                        ]
                    }
                elif split_id == 1:
                    pass
                elif split_id == 2:
                    pass
                elif split_id == 3:
                    pass
                elif split_id == 4:
                    pass

        if split is None:
            raise ValueError("Unknown datasplit '{}'".format(datasplit))
        else:
            return split

    @classmethod
    def get_targets(cls, video_ids, data_root, fps=1):
        assert (fps <= cls.video_fps and cls.video_fps % fps == 0)
        video_step = cls.video_fps // fps

        targets = dict()
        for video_id in video_ids:
            anno_labels = []
            f = open(os.path.join(data_root, "MultiBypass140", "labels", "csv", "{}.csv".format(video_id)), "r")
            reader = csv.reader(f, delimiter=',')
            next(reader, None)  # skip first row
            for row in reader:
                label = cls.get_label(row)
                if label != '-1':
                    anno_labels.append(cls.phase_map[label])
            f.close()

            targets[video_id] = anno_labels[::video_step]

        return targets

    @classmethod
    def get_label(cls, row):
        return row[2]


class MultiBypass140Phases(MultiBypass140Steps):
    num_phases = 12
    phase_labels = list(range(num_phases))

    phase_map = dict({str(i): i for i in phase_labels})
    phase_map['-1'] = -1

    @classmethod
    def get_label(cls, row):
        return row[1]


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