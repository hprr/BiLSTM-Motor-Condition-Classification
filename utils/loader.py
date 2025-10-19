import scipy.io
from typing import List, Dict, Any
class MatLoader:
    __slots__ = ("train", "label", "n_sample", "n_point")
    def __init__(self, mat_path: str):
        dat = scipy.io.loadmat(mat_path, squeeze_me=True)
        self.train = dat["train_data"]       # (329, 10000, 9)
        self.label = dat["label_data"]       # (329,)
        self.n_sample, self.n_point, _ = self.train.shape
    def slice(self, sample_id: int, start: int, count: int) -> List[Dict[str, Any]]:
        """返回[start, start+count)时间片的list-dict，零拷贝"""
        assert 0 <= sample_id < self.n_sample
        sig = self.train[sample_id, start:start+count, :8]   # 视图，不复制
        return [
            {
                "t": int(start + t),"V": vec[:3].tolist(),
                "I": vec[3:6].tolist(),"Ir": float(vec[6]),"Spd": float(vec[7]),
            }
            for t, vec in enumerate(sig)
        ]