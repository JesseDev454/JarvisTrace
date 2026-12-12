"""Design checks only. No training API, no retrieval scores and no data ingestion."""
from pathlib import Path
import json


def plan():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from peft import LoraConfig, TaskType
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,bias='none',
                      target_modules=['q_proj','v_proj'],task_type=TaskType.FEATURE_EXTRACTION)
    estimator=LogisticRegression(max_iter=1000)
    folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    return config,estimator,folds


if __name__=='__main__':
    config,model,folds=plan()
    target=Path('outputs/GateC/future')
    target.mkdir(exist_ok=False)
    config.save_pretrained(target)
    (target/'design.json').write_text(json.dumps(dict(folds=folds.n_splits,group='independent session and object',
        estimator=type(model).__name__,trained=hasattr(model,'coef_'),
        features=['frame_rank','crop_rank','OCR_agreement','motion_supported','missing_features'],
        constraints=['No fitting on current or sealed datasets','Use disjoint development and calibration sources',
                     'Retain missing evidence flags','Report Brier score and a reliability curve independently']),indent=2))
