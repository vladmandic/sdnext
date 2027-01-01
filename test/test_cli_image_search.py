"""Index and search a small local CLIP database without downloading weights."""

from pathlib import Path
import importlib.util
import runpy
import tempfile
import unittest


CLI = Path(__file__).resolve().parents[1] / 'cli' / 'image-search.py'


@unittest.skipUnless(importlib.util.find_spec('faiss'), 'requires FAISS')
class TestImageSearch(unittest.TestCase):
    def test_clip_search(self):
        import torch
        from PIL import Image
        import transformers
        from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPTokenizer

        image_db = runpy.run_path(str(CLI))['ImageDB']
        config = {'hidden_size': 16, 'intermediate_size': 32, 'num_hidden_layers': 1, 'num_attention_heads': 2}
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'tiny-clip'
            clip = CLIPConfig(projection_dim=768, text_config=config, vision_config={**config, 'image_size': 32, 'patch_size': 16})
            CLIPModel(clip).save_pretrained(model)
            CLIPImageProcessor(size={'shortest_edge': 32}, crop_size={'height': 32, 'width': 32}).save_pretrained(model)
            CLIPTokenizer().save_pretrained(model)
            tokenizer = transformers.AutoTokenizer
            db = image_db(model=str(model), dtype=torch.float32)
            db.init()
            images = []
            for color in ('red', 'blue'):
                path = str(model / f'{color}.png')
                images.append(path)
                Image.new('RGB', (32, 32), color).save(path)
                db.image(path)
            self.assertEqual(db.index.ntotal, 2)
            for query in (images[0], 'red'):
                with self.subTest(query=query):
                    hits = list(db.search(embed=db.embedding(query), k=10, d=0))
                    self.assertCountEqual([hit['filename'] for hit in hits], images)
            self.assertIs(transformers.AutoTokenizer, tokenizer)

    def test_metadata_search(self):
        import numpy as np

        db = runpy.run_path(str(CLI))['ImageDB']()
        db.add(np.ones((1, db.dimension), dtype=np.float32), filename='tree.png', metadata='Winter')
        self.assertEqual([r['filename'] for r in db.search(metadata='winter')], ['tree.png'])
