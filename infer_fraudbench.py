"""Run a trained research baseline on a local image without issuing a refund decision."""
import argparse,json
from pathlib import Path
import joblib
from PIL import Image,ImageOps
import torch
from torchvision.models import resnet18,ResNet18_Weights

def main():
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--artifacts',type=Path,default=Path('outputs/fraudbench'))
    a=p.parse_args()
    info=json.loads((a.artifacts/'metrics.json').read_text())
    # Only load the model created by your own trusted training run.
    head=joblib.load(a.artifacts/'classifier.joblib')
    weights=ResNet18_Weights.IMAGENET1K_V1
    model=resnet18(weights=weights); model.fc=torch.nn.Identity();model.eval()
    with Image.open(a.image) as im:
        batch=weights.transforms()(ImageOps.exif_transpose(im).convert('RGB')).unsqueeze(0)
    torch.set_num_threads(2)
    with torch.inference_mode():
        score=float(head.predict_proba(model(batch).numpy())[0,1])
    threshold=info['threshold_from_validation']
    print(json.dumps({'image_provenance_score':score,'threshold':threshold,
                      'review_signal':'manual_review' if score>=threshold else 'no_image_flag',
                      'note':'Experimental image signal only; genuine images can be flagged. No refund decision.'},indent=2))

if __name__=='__main__':main()
