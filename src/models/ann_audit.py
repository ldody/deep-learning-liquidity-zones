"""Read the CSV-only SLURM archive without extracting untrusted paths."""
from pathlib import Path
import io
import sys
import tarfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def audit(archive,out):
    out.mkdir(exist_ok=True,parents=True)
    with tarfile.open(archive) as t:
        files={i.name.split('/120930/')[-1]:t.extractfile(i).read() for i in t if i.isfile() and i.name.endswith('.csv')}
    def read(k):
        return pd.read_csv(io.BytesIO(files[k]))
    scores=read('folds.csv')
    assert len(scores)==90 and not scores.duplicated(['model','fold']).any()
    raw,logs,rows=[],[],[]
    for r in scores.itertuples():
        base=f'{r.model}/{r.fold}/'
        a=read(base+'assets.csv')
        assert a.n.sum()==r.n
        raw.append(a.assign(model=r.model,fold=r.fold))
        if pd.isna(r.trial):
            continue
        trials=read(base+'trials.csv')
        for t in trials.itertuples():
            k=base+str(t.number)+'.csv'
            if k not in files:
                continue
            l=read(k)
            l.epoch+=1
            logs.append(l.assign(model=r.model,fold=r.fold,trial=t.number,state=t.state,selected=t.number==r.trial))
            if t.number==r.trial:
                assert abs(l.val_loss.min()-l.val_loss.iloc[int(r.epoch)-1])<1e-6
                rows.append(dict(model=r.model,fold=r.fold,trial=t.number,epochs=len(l),best=int(r.epoch),
                    train_start=l.loss.iloc[0],train_end=l.loss.iloc[-1],validation_start=l.val_loss.iloc[0],
                    validation_best=l.val_loss.min(),validation_end=l.val_loss.iloc[-1],f1=r.f1,val_f1=r.val_f1))
    curves=pd.concat(logs,ignore_index=True)
    summary=pd.DataFrame(rows)
    assert len(summary)==70
    assets=pd.concat(raw,ignore_index=True)
    ranking=read('ranking.csv')
    np.testing.assert_allclose(ranking.f1,ranking.model.map(scores.groupby('model').f1.mean()))
    for name,g in [('ranking',ranking),('folds',scores),('assets',assets),('checkpoints',summary),('training',curves)]:
        g.to_csv(out/(name+'.csv'),index=False)
    print(ranking[['model','f1','precision','recall','seconds']].round(4))
    print(summary.groupby('model')[['epochs','best','validation_start','validation_best','validation_end','val_f1']].median().round(5).to_string())
    print(assets.groupby(['model','fold']).asset.nunique().value_counts(),assets.asset.nunique(),len(logs))
    print('caps',summary[summary.epochs==100].groupby('model').size())
    print('wins',scores.pivot(index='fold',columns='model',values='f1').apply(lambda s:(s<scores.query("model=='cnn_gru'").f1.values).sum()))
    fig,axes=plt.subplots(7,10,figsize=(19,12))
    for ax,((model,fold),g) in zip(axes.flat,curves[curves.selected].groupby(['model','fold'])):
        ax.plot(g.epoch,g.loss,color='#24738a')
        ax.plot(g.epoch,g.val_loss,color='#ce5f36')
        ax.axvline(g.epoch.loc[g.val_loss.idxmin()],color='#32424e',ls=':',lw=1)
        ax.tick_params(labelsize=7)
        if fold==0: ax.set_ylabel(model)
        if model=='attention': ax.set_title(f'Fold {fold+1}')
    fig.suptitle('Selected trials     /     Blue = training     Orange = validation     Dotted = best validation epoch     /     Independent scales')
    fig.tight_layout()
    fig.savefig(out/'curves.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path('results/ann'))
