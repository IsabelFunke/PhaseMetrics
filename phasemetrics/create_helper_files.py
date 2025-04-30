import os
from collections import namedtuple
import pickle
import yaml
import json
import pandas as pd


# points to the MultiBypass140 repository
ROOT_DIR = "/mnt/ceph/tco/TCO-Staff/Datasets/SharedDatasets/MultiBypass140/MultiBypass140"


def read_pkl_data(pkl_path):
    with open(pkl_path, "rb") as fp:
        data = pickle.load(fp)
        fp.close()

    return data


def get_pkl_path(source, split, subset):
    return os.path.join(ROOT_DIR, 'labels', source, 'labels_by70_splits', 'labels', subset,
                        '1fps_100_{}.pickle'.format(split) if subset == "train" else '1fps_{}.pickle'.format(split))


def to_int(video_id):
    return int(video_id[-2:])


def to_video_id(id, source='bern'):
    if source == 'bern':
        return f"BBP{id:02d}"
    else:  # source == 'strasbourg'
        return f"SBP{id:02d}"


def get_datasplit(source='bern'):
    out_dir = os.path.join(ROOT_DIR, 'datasplits', 'camma')
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    out_file = os.path.join(out_dir, '{}.yml'.format(source))

    if source == 'multi':
        data = dict()
        for split in list(range(5)):
            data[split] = dict()
            for subset in ['train', 'val', 'test']:
                data[split][subset] = sorted(list(read_pkl_data(get_pkl_path('bern', split, subset)).keys()))
                data[split][subset] += sorted(list(read_pkl_data(get_pkl_path('strasbourg', split, subset)).keys()))
        yaml.safe_dump(data, stream=open(out_file, 'w'), default_flow_style=False)
    else:
        assert source in ['bern', 'strasbourg']

        data = dict()
        for split in list(range(5)):
            data[split] = dict()
            video_ids = dict()
            for subset in ['train', 'val', 'test']:
                data[split][subset] = sorted(list(read_pkl_data(get_pkl_path(source, split, subset)).keys()))
                video_ids[subset] = ([to_int(video_id) for video_id in data[split][subset]])

            # check disjointness
            assert len([video_id for video_id in range(1, 71) if
                        video_id in video_ids['train'] and video_id in video_ids['val']]) == 0
            assert len([video_id for video_id in range(1, 71) if
                        video_id in video_ids['train'] and video_id in video_ids['test']]) == 0
            assert len([video_id for video_id in range(1, 71) if
                        video_id in video_ids['val'] and video_id in video_ids['test']]) == 0

            # check completeness
            assert sorted(video_ids['train'] + video_ids['val'] + video_ids['test']) == list(range(1, 71))

        all_test_ids = []
        for split in list(range(5)):
            test_ids = [
                to_int(video_id) for video_id in read_pkl_data(get_pkl_path(source, split, subset="test")).keys()
            ]
            all_test_ids.extend(test_ids)
        all_test_ids = sorted(all_test_ids)

        missing = [video_id for video_id in range(1, 71) if video_id not in all_test_ids]
        duplicates = list()
        for i in range(len(all_test_ids) - 1):
            if all_test_ids[i + 1] == all_test_ids[i]:
                duplicates.append(all_test_ids[i])

        print("***** {} datasplit *****".format(source))
        print("total test cases: ", len(all_test_ids))
        print("{} missing test cases: {}".format(len(missing), missing))
        print("{} duplicated test cases: {}".format(len(duplicates), duplicates))

        assert 70 + len(duplicates) - len(missing) == len(all_test_ids)

        yaml.safe_dump(data, stream=open(out_file, 'w'), default_flow_style=False)


def json_to_csv(id, source='bern', fps=25):
    assert 0 < id <= 70
    out_dir = os.path.join(ROOT_DIR, 'labels', 'csv')
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    out_file = os.path.join(out_dir, to_video_id(id, source) + ".csv")

    json_path = os.path.join(ROOT_DIR, 'labels', source, 'labels_by70', '{}.mp4.json'.format(to_video_id(id, source)))
    with open(json_path, 'r') as f:
        parsed_data = json.load(f)

    Segment = namedtuple('Segment', ['label_id', 'start', 'end'])

    phase_segments = [Segment(segment['label_id'], segment['start'], segment['end'])
                      for segment in parsed_data['phases'] if segment['label_id'] < 12]
    phase_segments = sorted(phase_segments, key=lambda t: t.start)
    for i in range(len(phase_segments) - 1):
        assert phase_segments[i].end == phase_segments[i + 1].start
    min_time_annotated = phase_segments[0].start
    max_time_annotated = phase_segments[-1].end

    step_segments = [Segment(segment['label_id'], segment['start'], segment['end']) for segment in parsed_data['steps']]
    step_segments = sorted(step_segments, key=lambda t: t.start)
    assert min_time_annotated == step_segments[0].start
    assert max_time_annotated == step_segments[-1].end

    if min_time_annotated > 0:
        phase_segments = [Segment(-1, 0, min_time_annotated)] + phase_segments
        step_segments = [Segment(-1, 0, min_time_annotated)] + step_segments

    phase = []
    for segment in phase_segments:
        phase += [segment.label_id] * (segment.end - segment.start)
    step = []
    for segment in step_segments:
        step += [segment.label_id] * (segment.end - segment.start)
    assert len(phase) == max_time_annotated
    assert len(step) == max_time_annotated

    ANNO_FPS = 1000
    phase = phase[::ANNO_FPS // fps]
    step = step[::ANNO_FPS // fps]
    df = pd.DataFrame({'phase': phase, 'step': step})
    df.to_csv(out_file, index_label='frame_id')


def read_pkl_annotation(id, source='bern'):
    assert 0 < id <= 70

    # find pkl path
    for subset in ['train', 'val', 'test']:
        video_ids = [
            to_int(video_id) for video_id in read_pkl_data(get_pkl_path(source, 0, subset)).keys()
        ]
        if id in video_ids:
            break

    anno = read_pkl_data(get_pkl_path(source, 0, subset))[to_video_id(id, source)]
    frame_ids = [a['Original_frame_id'] for a in anno]
    phase = [a['Phase_gt'] for a in anno]
    step = [a['Step_gt'] for a in anno]
    assert frame_ids == list(range(frame_ids[0], frame_ids[-1] + 1))

    print(frame_ids)
    print(phase)
    print(step)


if __name__ == '__main__':
    for source in ['strasbourg', 'bern']:
        for i in range(1, 71):
            json_to_csv(i, source, fps=25)
