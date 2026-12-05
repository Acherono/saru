from pathlib import Path
from scripts.dataset_loader import ZurichMAVLoader

loader = ZurichMAVLoader(Path('data/zurich_mav'))
print(list(loader._gt_pose_by_imgid.keys())[:5])
print(len(loader._gt_pose_by_imgid))
print(loader._gt_pose_by_imgid.get(1))
print(loader.get_sequence(max_frames=3)[0].pose_gt)
