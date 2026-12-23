from urllib.request import urlretrieve
from pathlib import Path
from PIL import Image

ids={'real':'1156e0f6-9205-4b77-8f91-d0817a608776','ai':'c8f10503-abd0-41ba-8908-88957df49180'}
for label, uid in ids.items():
    folder=Path('data/demo')/label
    folder.mkdir(exist_ok=True,parents=True)
    filename=folder.parent/(label+'.png')
    if not filename.exists():
        urlretrieve('https://github.com/user-attachments/assets/'+uid,filename)
    with Image.open(filename) as img:
        print(label,img.size)
        assert img.size==(7500,2250)
        for i in range(30):
            x,y=i%10*750,i//10*750
            img.crop((x+65,y+65,x+685,y+685)).convert('RGB').save(folder/f'{i:02}.png')
