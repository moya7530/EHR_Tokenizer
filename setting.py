## Data path configuration
#
# Point these globs at your own preprocessed MIMIC-IV patient pickle files.
# Each pickle is a single patient's EHR DataFrame (see README / dataloader).
# MIMIC-IV requires PhysioNet credentialing and is NOT distributed here.

data_path_dict = {
    # Per-patient pickle globs used by the data loaders.
    'train': './data/mimic_4/train/*.pkl',
    'test':  './data/mimic_4/test/*.pkl',

    # MIMIC-IV pretraining split (trainer/Pretrain.py).
    'mimiciv_train': './data/mimic_4/train/*.pkl',
}
