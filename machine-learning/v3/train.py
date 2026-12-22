"""Train a candidate five-class field model; never overwrite public/models."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from dataset import CLASSES, validate, load_pair
from vision import SIZE, SEG_THRESHOLD, prepare_sample, masked_crop
from decisions import calibrate, report

def segmenter():
    L = tf.keras.layers
    inp = L.Input((SIZE,SIZE,3))
    x = L.Conv2D(16,3,padding="same",activation="relu")(inp)
    skip = L.Conv2D(16,3,padding="same",activation="relu")(x)
    x = L.MaxPooling2D()(skip)
    x = L.Conv2D(32,3,padding="same",activation="relu")(x)
    skip2 = L.Conv2D(32,3,padding="same",activation="relu")(x)
    x = L.MaxPooling2D()(skip2)
    x = L.Conv2D(64,3,padding="same",activation="relu")(x)
    x = L.UpSampling2D()(x)
    x = L.Concatenate()([x,skip2])
    x = L.Conv2D(32,3,padding="same",activation="relu")(x)
    x = L.UpSampling2D()(x)
    x = L.Concatenate()([x,skip])
    x = L.Conv2D(16,3,padding="same",activation="relu")(x)
    return tf.keras.Model(inp,L.Conv2D(1,1,activation="sigmoid")(x),name="field_segmenter")

def seg_loss(y,p):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y,p))
    inter = tf.reduce_sum(y*p,axis=(1,2,3))
    dice = (2*inter+1)/(tf.reduce_sum(y+p,axis=(1,2,3))+1)
    return bce + 1-tf.reduce_mean(dice)

def classifier(kind):
    L = tf.keras.layers
    inp = L.Input((SIZE,SIZE,3))
    if kind == "mobilenet":
        # Download is optional; no paid API required. Inputs are [0,1], convert to [0,255].
        backbone = tf.keras.applications.MobileNetV3Small(input_shape=(SIZE,SIZE,3),include_top=False,weights="imagenet",include_preprocessing=True)
        backbone.trainable = False
        x = backbone(inp*255,training=False)
    else:
        x = inp
        for channels in (24,48,96):
            x = L.Conv2D(channels,3,padding="same",activation="relu")(x)
            x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(.25)(x)
    return tf.keras.Model(inp,L.Dense(len(CLASSES),activation="softmax")(x),name="field_classifier_"+kind)

def load_split(root, rows, split):
    subset = [r for r in rows if r["split"]==split]
    pairs = [prepare_sample(*load_pair(root,r)) for r in subset]
    return subset,np.stack([p[0] for p in pairs]),np.stack([p[1] for p in pairs])[...,None]

def ds(x,y,shuffle=False):
    data=tf.data.Dataset.from_tensor_slices((x,y))
    if shuffle: data=data.shuffle(min(len(x),1024),seed=42)
    return data.batch(16).map(lambda a,b:(tf.cast(a,tf.float32)/255,b),num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

def infer_masks(seg,x):
    data=tf.data.Dataset.from_tensor_slices(x).batch(16).map(lambda a:tf.cast(a,tf.float32)/255)
    return seg.predict(data,verbose=0)[...,0]>=SEG_THRESHOLD

def crops_for(x,masks):
    return [masked_crop(im,mask) for im,mask in zip(x,masks)]

def cls_data(rows,crops):
    selected=[(crop,CLASSES.index(r["label"])) for r,crop in zip(rows,crops) if crop is not None and r["label"] in CLASSES]
    if not selected or set(y for _,y in selected)!=set(range(len(CLASSES))):
        raise RuntimeError("Segmentation left one or more known classes without usable crops.")
    return np.stack([x for x,_ in selected]),np.array([y for _,y in selected])

def records(model,rows,x,masks):
    output=[]
    for r,crop,mask in zip(rows,crops_for(x,masks),masks):
        start=time.perf_counter()
        p=None if crop is None else model(crop[None].astype(np.float32)/255,training=False).numpy()[0].tolist()
        output.append({"label":r["label"],"area":float(mask.mean()),"probs":p,"classifier_ms":(time.perf_counter()-start)*1000})
    return output

def mask_metrics(pred,truth):
    truth=truth[...,0]>0
    inter=np.logical_and(pred,truth).sum()
    union=np.logical_or(pred,truth).sum()
    return {"pixel_iou":float(inter/union) if union else None,"pixel_dice":float(2*inter/(pred.sum()+truth.sum())) if pred.sum()+truth.sum() else None}

def export_saved(model,path):
    @tf.function(input_signature=[tf.TensorSpec([None,SIZE,SIZE,3],tf.float32,name="image")])
    def serving(image): return {"prediction":model(image,training=False)}
    tf.saved_model.save(model,str(path),signatures={"serving_default":serving})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--classifier",choices=["cnn","mobilenet","both"],default="both")
    p.add_argument("--max-far",type=float,default=0.05)
    p.add_argument("--max-frr",type=float,default=0.10)
    p.add_argument("--max-unknown-accept",type=float,default=0.10)
    p.add_argument("--min-unknown-reject",type=float,default=0.50)
    p.add_argument("--min-known-accuracy",type=float,default=0.50)
    p.add_argument("--min-coverage",type=float,default=0.50)
    a=p.parse_args()
    if a.epochs<1: raise ValueError("epochs must be positive")
    out=Path(a.out).resolve()
    if "public" in out.parts: raise ValueError("Candidate artifacts must not be written into public/")
    out.mkdir(parents=True,exist_ok=False)
    tf.keras.utils.set_random_seed(42)
    rows,counts=validate(a.root,a.manifest)
    tr,tx,ty=load_split(a.root,rows,"train")
    va,vx,vy=load_split(a.root,rows,"val")
    seg=segmenter()
    seg.compile(optimizer="adam",loss=seg_loss)
    h=seg.fit(ds(tx,ty,True),validation_data=ds(vx,vy),epochs=a.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
    tm,vm=infer_masks(seg,tx),infer_masks(seg,vx)
    cx,cy=cls_data(tr,crops_for(tx,tm))
    dx,dy=cls_data(va,crops_for(vx,vm))
    candidates=[]
    comparisons={}
    for kind in (["cnn","mobilenet"] if a.classifier=="both" else [a.classifier]):
        model=classifier(kind)
        model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        hist=model.fit(ds(cx,cy,True),validation_data=ds(dx,dy),epochs=a.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
        vr=records(model,va,vx,vm)
        try:
            thresholds=calibrate(
                vr,
                max_far=a.max_far,
                max_frr=a.max_frr,
                max_unknown_accept=a.max_unknown_accept,
                min_unknown_reject=a.min_unknown_reject,
                min_known_accuracy=a.min_known_accuracy,
                min_coverage=a.min_coverage,
            )
        except RuntimeError as exc:
            comparisons[kind]={"status":"failed_validation","reason":str(exc),"history":hist.history}
            continue
        result=report(vr,*thresholds)
        comparisons[kind]={"status":"calibrated","validation":result,"history":hist.history}
        candidates.append((result["known_end_to_end_accuracy"]["rate"],kind,model,thresholds))
    (out/"validation.json").write_text(json.dumps({"counts":counts,"segmentation":mask_metrics(vm,vy),"segmentation_history":h.history,"candidate_comparison":comparisons,"usable_train_crops":len(cx),"usable_val_crops":len(dx)},indent=2))
    if not candidates:
        raise RuntimeError("No candidate passed validation. See validation.json.")
    _,kind,model,thresholds=max(candidates,key=lambda v:v[0])
    # Only the selected validation winner sees the independent test set.
    te,ex,ey=load_split(a.root,rows,"test")
    start=time.perf_counter()
    em=infer_masks(seg,ex)
    seg_ms=(time.perf_counter()-start)*1000/len(ex)
    test_records=records(model,te,ex,em)
    results=report(test_records,*thresholds)
    results.update({"selected_model":kind,"dataset_counts":counts,"segmentation":mask_metrics(em,ey),"mean_segmentation_ms_per_image_batched":seg_ms,"mean_classifier_ms_per_input":float(np.mean([r["classifier_ms"] for r in test_records])),"seed":42,"tensorflow":tf.__version__,"input_size":SIZE,"status":"candidate_only_not_approved_for_deployment"})
    (out/"test_report.json").write_text(json.dumps(results,indent=2))
    seg.save(out/"segmenter.keras")
    model.save(out/"classifier.keras")
    export_saved(seg,out/"segmenter_savedmodel")
    export_saved(model,out/"classifier_savedmodel")
    (out/"candidate_metadata.json").write_text(json.dumps({"version":"ricelens-v3-candidate","classes":list(CLASSES),"size":SIZE,"segmentationThreshold":SEG_THRESHOLD,"areaThreshold":thresholds[0],"confidenceThreshold":thresholds[1],"approved":False},indent=2))
    print(json.dumps(results,indent=2))

if __name__=="__main__":
    main()
