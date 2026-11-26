"""Task 4 metrics implemented with Python/NumPy (no scikit-learn)."""
import numpy as np

def accuracy(y_true,y_pred):
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred)
    if len(y_true)==0: return 0.0
    return float(np.sum(y_true==y_pred)/len(y_true))

def confusion_matrix(y_true,y_pred,num_classes=6):
    cm=np.zeros((num_classes,num_classes),dtype=np.int64)
    for t,p in zip(np.asarray(y_true).reshape(-1),np.asarray(y_pred).reshape(-1)):
        cm[int(t),int(p)]+=1
    return cm

def per_class_accuracy(cm):
    cm=np.asarray(cm); row_sum=cm.sum(axis=1)
    return np.divide(cm.diagonal(),row_sum,out=np.zeros_like(cm.diagonal(),dtype=float),where=row_sum!=0)
