# TTS-Sample

Bu proje, metinden sese (Text-to-Speech, TTS) dönüşümünü örnekleyen Jupyter Notebook ve Python kodları içerir.

## İçerik

- TTS Pipeline adımları ve açıklamaları
- Coqui TTS ve Facebook MMS-TTS modelleriyle örnek uygulamalar
- Kurulum ve kullanım yönergeleri

## Kurulum

Gerekli Python paketlerini yüklemek için:

```bash
pip install TTS torch transformers accelerate
```

## Kullanım

### Coqui TTS ile Ses Üretimi

```python
from TTS.api import TTS
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
tts.tts_to_file(
    text="Merhaba, nasılsın?",
    speaker_wav="my/cloning/audio.wav",
    language="tr",
    file_path="output.wav"
)
```

### Facebook MMS-TTS ile Ses Üretimi

```python
from transformers import VitsModel, AutoTokenizer
import torch

model = VitsModel.from_pretrained("facebook/mms-tts-tur")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-tur")
text = "örnek türkçe metini okuyorum"
inputs = tokenizer(text, return_tensors="pt")
with torch.no_grad():
    output = model(**inputs).waveform
```

Jupyter ortamında sesi dinlemek için:

```python
from IPython.display import Audio
Audio(output, rate=model.config.sampling_rate)
```

## Notlar

- Notebook dosyasında TTS sistemlerinin temel adımları ve örnek kodlar açıklanmıştır.
- GPU ortamında daha hızlı sonuç alınabilir.

## Lisans

MIT