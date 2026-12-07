"""Make a refit source npz: v24 arrays with new angle_words (weights unchanged). usage: mk_src.py WORDS.npy OUT.npz"""
import sys, numpy as np
z = np.load('/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos/submission.npz')
arr = {k: np.array(z[k]) for k in z.files}
arr['angle_words'] = np.load(sys.argv[1]).astype(z['angle_words'].dtype)
np.savez(sys.argv[2], **{k: arr[k] for k in z.files})
