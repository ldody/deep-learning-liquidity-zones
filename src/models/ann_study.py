"""One validation-only selection study per architecture and rolling fold."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from ann_price import EXPERIMENTS, tick_inputs, asset_profile, interval_scores, select_cut
from zone_segmentation import load, network, metrics, intervals, HALF, WIDTH

MODELS = ('frequency','pivot','logistic','linear_svm','mlp','cnn','gru','cnn_gru','attention')
WINDOWS = [30,60,100,150]
CUTS = [.005,.01,.02,.03,.05,.075,.1,.15,.2,.3,.4,.5,.6,.7,.8]


def features(d, length):
    x = d[0][:,-length:].copy()
    v = x[:,:,4]
    v -= v.min(axis=1,keepdims=True)
    v /= np.maximum(v.max(axis=1,keepdims=True),1e-8)
    return x


def pivot(d, meta, length):
    from tick_recovery import GRIDS, euros
    x,_,_,center,assets = d
    x = x[:,-length:]
    p,h,l = x[:,:,3].mean(1),x[:,:,1].max(1),x[:,:,2].min(1)
    points = np.stack([[2*p-h,p-h+l,l-2*(h-p)],[2*p-l,p+h-l,h+2*(p-l)]],axis=0).transpose(2,0,1)
    pos = np.zeros_like(points)
    for m in meta:
        a = m['asset']
        i = assets==a
        shift = points[i]*m['radius']
        if m['banded']:
            bounds,ticks,origins = GRIDS[a]
            prices = euros(center[i],a)[:,None,None]+shift
            j = (np.searchsorted(bounds,prices,side='right')-1).clip(0,len(ticks)-1)
            pos[i] = origins[j]+(prices-bounds[j])/ticks[j]-center[i,None,None]
        else:
            pos[i] = shift/m['tick']
    return np.abs(np.arange(-HALF,HALF+1)-np.rint(pos)[:,:,:,None]).min(2)


def choose(y, pred, cuts):
    if not y.any():
        raise ValueError('No validation positives')
    def score(c):
        z = pred>=c
        return float(2*(y & z).sum()/(y.sum()+z.sum()))
    return max(((score(c),c) for c in cuts),key=lambda pair:pair[0])


def parameters(t,name):
    cat=t.suggest_categorical
    cfg=dict(lookback=cat('lookback',WINDOWS),lr=t.suggest_float('lr',1e-4,.01,log=True),
             batch=cat('batch',[128,256,512]))
    if name in MODELS[2:4]:
        cfg['penalty']=t.suggest_float('penalty',1e-9,1e-5,log=True)
        return cfg
    cfg.update(dense=cat('dense',[32,64,128]),dropout=cat('dropout',[0.,.1,.2,.3]),
               optimizer=cat('optimizer',['Adam','AdamW']))
    if name in ('cnn','cnn_gru','attention'):
        cfg.update(filters=cat('filters',[16,32,64]),kernel=cat('kernel',[3,5,7]))
    if name in ('gru','cnn_gru','attention'):
        cfg.update(units=cat('units',[16,32,64]),layers=cat('layers',[1,2]))
    return cfg


def build(tf,name,cfg):
    if name in EXPERIMENTS:
        return network(tf,'cnn',channels=4,decoder=name in ('tick_decoder','tick_focal'),
                       focal=name=='tick_focal',**cfg)
    if name not in MODELS[2:4]:
        return network(tf,name,**cfg)
    L=tf.keras.layers
    model=tf.keras.Sequential([tf.keras.Input((cfg['lookback'],5)),L.Flatten(),
        L.Dense(2*WIDTH,kernel_regularizer=tf.keras.regularizers.l2(cfg['penalty'])),
        L.Reshape((2,WIDTH))])
    loss=(tf.keras.losses.BinaryCrossentropy(from_logits=True) if name=='logistic'
          else tf.keras.losses.SquaredHinge())
    model.compile(tf.keras.optimizers.Adam(cfg['lr']),loss=loss)
    return model


def optimize(args,folder,train,val,test,deadline):
    import tensorflow as tf
    name=args.model
    price=name in EXPERIMENTS
    def inputs(d,length):
        return d[0][:,-length:,:4] if price else features(d,length)
    svm=name=='linear_svm'
    cuts=[-2,-1.5,-1.25,-1.1,-1,-.95,-.9,-.8,-.6,-.4,-.2,0,.2,.4,.6] if svm else CUTS
    study=optuna.create_study(study_name=name,direction='maximize',load_if_exists=True,
        storage=JournalStorage(JournalFileBackend(str(folder/'study.log'), lock_obj=JournalFileOpenLock(str(folder/'study.log')))),
        sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8,n_warmup_steps=8))
    if study.trials:
        study.sampler = optuna.samplers.TPESampler(seed=42+len(study.trials),n_startup_trials=8)
    def predict(model,x):
        z=model.predict(x,batch_size=512,verbose=0)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite scores")
        return z if svm else tf.sigmoid(z).numpy()
    def objective(t):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        cfg=parameters(t,'cnn' if price else name)
        model=build(tf,name,cfg)
        path=folder/f'{t.number}.weights.h5'
        class Monitor(tf.keras.callbacks.Callback):
            best=np.inf
            def on_train_batch_end(self,batch,logs=None):
                if time.monotonic()>=deadline:
                    raise TimeoutError
            def on_epoch_end(self,epoch,logs=None):
                v=logs['val_loss']
                if not np.isfinite(v):
                    raise optuna.TrialPruned()
                if price:
                    f1,cut=select_cut(val[1],predict(model,xv),cuts)
                    logs.update(val_f1=f1,val_cut=cut)
                    v=-f1
                if v<self.best:
                    self.best=v
                    model.save_weights(str(path))
                    t.set_user_attr('epoch',epoch+1)
                t.report(-float(v),epoch)
                if t.should_prune():
                    raise optuna.TrialPruned()
        cb=tf.keras.callbacks
        xv=inputs(val,cfg['lookback'])
        logger=cb.CSVLogger(str(folder/f'{t.number}.csv'))
        callbacks=[cb.ReduceLROnPlateau(factor=.5,patience=4,min_lr=1e-6)]
        if price:
            callbacks.extend([Monitor(),logger,cb.EarlyStopping(monitor='val_f1',mode='max',patience=10,min_delta=.0001)])
        else:
            callbacks.extend([cb.EarlyStopping(patience=10,min_delta=.0001),logger,Monitor()])
        model.fit(inputs(train,cfg['lookback']),train[1],validation_data=(xv,val[1]),
            batch_size=cfg['batch'],epochs=args.epochs,verbose=2,callbacks=callbacks)
        model.load_weights(str(path))
        score,cut=choose(val[1],predict(model,xv),cuts)
        t.set_user_attr('cut',cut)
        t.set_user_attr('parameters',model.count_params())
        return score
    remaining=args.trials-sum(t.state.name in ('COMPLETE','PRUNED') for t in study.trials)
    if remaining>0:
        try:
            study.optimize(objective,n_trials=remaining,timeout=max(0,deadline-time.monotonic()),gc_after_trial=True)
        except TimeoutError:
            pass
    study.trials_dataframe().to_csv(folder/'trials.csv',index=False)
    if sum(t.state.name in ('COMPLETE','PRUNED') for t in study.trials)<args.trials:
        raise RuntimeError('Study budget reached. Resume this worker before scoring.')
    best=study.best_trial
    tf.keras.backend.clear_session()
    model=build(tf,name,best.params)
    model.load_weights(str(folder/f'{best.number}.weights.h5'))
    return (predict(model,inputs(test,best.params['lookback']))>=best.user_attrs['cut'],
            dict(**best.params,**best.user_attrs,val_f1=best.value,trial=best.number))


def run(args):
    started=time.monotonic()
    folder=(args.root/'price_v1' if args.model in EXPERIMENTS else args.root)/args.model/str(args.fold)
    folder.mkdir(parents=True,exist_ok=True)
    config=json.dumps(vars(args),default=str,sort_keys=True)
    cfg=folder/'config.json'
    if cfg.exists() and cfg.read_text()!=config:
        raise ValueError('Use a new study folder for changed settings')
    cfg.write_text(config)
    if (folder/'scores.csv').exists():
        return
    (train,val,test),meta=load(args.root/'cache',args.fold,args.assets)
    if train[0].shape[1]!=150 or meta[0]['setting']!='gmm_k10_diag_guarded':
        raise ValueError('Rebuild 150-bar guarded cache')
    if args.model in EXPERIMENTS:
        if any(m['bar_label']!='end' for m in meta):
            raise ValueError('Price study requires end-labelled candles')
        coverage=pd.DataFrame(meta)[['asset','matched','clipped','intervals']]
        coverage.to_csv(folder/'cache_coverage.csv',index=False)
        print('Clipped target intervals',coverage.clipped.sum(),'of',coverage.intervals.sum())
    if args.model.startswith('tick_'):
        for part in (train,val,test):
            tick_inputs(part,meta)
    if args.model=='asset_frequency':
        score,cut=select_cut(val[1],asset_profile(train,val),CUTS)
        pred=asset_profile(train,test)>=cut
        best=dict(val_f1=score,cut=cut)
    elif args.model=='frequency':
        freq=train[1].mean(0)
        score,cut=choose(val[1],np.broadcast_to(freq,val[1].shape),CUTS)
        pred=np.broadcast_to(freq>=cut,test[1].shape)
        best=dict(val_f1=score,cut=cut)
    elif args.model=='pivot':
        grid=[]
        for window in WINDOWS:
            dist=pivot(val,meta,window)
            for width in [0,1,2,3,5]:
                grid.append(dict(lookback=window,width=width,val_f1=metrics(val[1],dist<=width)['f1']))
        pd.DataFrame(grid).to_csv(folder/'trials.csv',index=False)
        best=max(grid,key=lambda row:row['val_f1'])
        pred=pivot(test,meta,best['lookback'])<=best['width']
    else:
        pred,best=optimize(args,folder,train,val,test,started+args.minutes*60)
    _,truth,t,center,assets=test
    intervals(pred,assets,t,center,meta).to_csv(folder/'zones.csv.gz',index=False)
    np.savez(folder/'predictions.npz',minute=t,asset=assets,center=center,
             truth=np.packbits(truth,axis=-1),pred=np.packbits(pred,axis=-1))
    pd.DataFrame([dict(asset=a,**metrics(truth[assets==a],pred[assets==a]))
                  for a in np.unique(assets)]).to_csv(folder/'assets.csv',index=False)
    row=dict(model=args.model,fold=args.fold,**best,**metrics(truth,pred),seconds=time.monotonic()-started)
    if args.model in EXPERIMENTS:
        row.update(interval_scores(truth,pred))
    print(row)
    pd.DataFrame([row]).to_csv(folder/'pending.csv',index=False)
    (folder/'pending.csv').replace(folder/'scores.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('model',choices=(*MODELS,*EXPERIMENTS,'report','price_report'))
    p.add_argument('--fold',type=int,default=0)
    p.add_argument('--assets',type=int,default=39)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--trials',type=int,default=30)
    p.add_argument('--minutes',type=int,default=1380)
    p.add_argument('--nfolds',type=int,default=10)
    args=p.parse_args()
    if args.model in ('report','price_report'):
        cols=['f1','iou','precision','recall','count_mae','seconds']
        if args.model=='price_report':
            MODELS=EXPERIMENTS
            args.root=args.root/'price_v1'
            cols+=['interval_f1','interval_precision','interval_recall']
        scores=pd.concat([pd.read_csv(args.root/m/str(i)/'scores.csv') for i in range(args.nfolds) for m in MODELS])
        if scores.groupby('fold').n.nunique().max()!=1:
            raise ValueError('Mismatched test samples')
        scores.to_csv(args.root/'folds.csv',index=False)
        ranking=scores.groupby('model')[cols].mean().sort_values(
            'f1',ascending=False)
        ranking['f1_sd']=scores.groupby('model').f1.std()
        ranking.to_csv(args.root/'ranking.csv')
    else:
        run(args)
