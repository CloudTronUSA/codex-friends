# Example friends

This folder holds one character in two outfits, each a complete friend:

- `misaka`: Misaka Mikoto in her summer uniform.
- `misaka-winter`: the same in her winter uniform.

## Obtain the models:

Download the models from https://sfmlab.com/project/4a14fb0c-0120-4f29-9800-608545adc677/

Then, unzip the downloaded files and convert them to glb format using mdl2glb.py supplied in this folder:
```
python mdl2glb.py (path to extracted folder)
```

You should then be able to find the glb files in ./out. Note that there might be multiple extracted models, the only two you want are `misakamikotouniform.glb` and `misakamikotowinter.glb`. Put them in `misaka/` and `misaka-winter/` repectively and rename them to `model.glb`.

## The character

Misaka Mikoto is a character from _A Certain Scientific Railgun_. The character, the models and the voice belong to their respective owners.