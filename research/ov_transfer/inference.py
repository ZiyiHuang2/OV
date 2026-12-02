"""Common full-image, sliding-window, and rotation inference on native pixels."""
import torch

def starts(length,window,stride):
    if length<=window:
        return [0]
    axis=list(range(0,length-window+1,stride))
    if axis[-1]!=length-window:
        axis.append(length-window)
    return axis

def tiled(predict,images,text,window,stride):
    if images.shape[0]!=1 or not 0<stride<=window:
        raise ValueError("Tiled inference requires batch=1 and 0<stride<=window")
    h,w=images.shape[-2:]
    total=torch.zeros((1,len(text),h,w),device=images.device,dtype=torch.float32)
    count=torch.zeros((h,w),device=images.device,dtype=torch.float32)
    for y in starts(h,window,stride):
        for x in starts(w,window,stride):
            y2,x2=min(y+window,h),min(x+window,w)
            total[:,:,y:y2,x:x2]+=predict(images[:,:,y:y2,x:x2],text)
            count[y:y2,x:x2]+=1
    return total/count

def infer(predict,images,text,mode="whole",window=512,stride=256,rotations=(0,)):
    if mode not in ("whole","slide","whole_plus_slide") or not rotations or len(set(rotations))!=len(rotations) or any(x not in (0,90,180,270) for x in rotations):
        raise ValueError("Invalid inference configuration")
    total=None
    for angle in rotations:
        turns=angle//90
        im=torch.rot90(images,turns,(-2,-1)) if turns else images
        if mode=="whole":
            logits=predict(im,text)
        elif mode=="slide":
            logits=tiled(predict,im,text,window,stride)
        else:
            logits=(predict(im,text)+tiled(predict,im,text,window,stride))*.5
        logits=torch.rot90(logits,-turns,(-2,-1)) if turns else logits
        total=logits if total is None else total+logits
    return total/len(rotations)


def metrics(confusion,classes,groups=None):
    matrix=confusion.double()
    tp=matrix.diag()
    gt=matrix.sum(1); predicted=matrix.sum(0)
    union=gt+predicted-tp
    def ratio(num,den):
        return [float(100*n/d) if d else None for n,d in zip(num,den)]
    iou=ratio(tp,union)
    def mean(xs):
        xs=[x for x in xs if x is not None]
        return sum(xs)/len(xs) if xs else None
    result={"miou_percent":mean(iou),"class_iou":dict(zip(classes,iou)),
            "class_precision":dict(zip(classes,ratio(tp,predicted))),
            "class_recall":dict(zip(classes,ratio(tp,gt))),
            "gt_pixels":dict(zip(classes,gt.long().tolist())),
            "predicted_pixels_on_valid":dict(zip(classes,predicted.long().tolist())),
            "confusion_matrix":confusion.tolist(),"mean_rule":"classes with nonempty GT/pred union"}
    if groups:
        if sorted(c for values in groups.values() for c in values)!=sorted(classes):
            raise ValueError("Semantic groups must partition target labels exactly")
        result["group_miou"]={name:mean([iou[classes.index(c)] for c in values]) for name,values in groups.items()}
    return result
