import gradio as gr
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from datasets import Audio, load_dataset
from transformers import AutoProcessor, WhisperFeatureExtractor

# 1. Load and clean dataset
minds = load_dataset("PolyAI/minds14", name="en-AU", split="train")
id2label = minds.features["intent_class"].int2str
minds = minds.remove_columns(["lang_id", "english_transcription"])

# 2. Resample to 16kHz and filter by duration
minds = minds.cast_column("audio", Audio(sampling_rate=16_000))
MAX_DURATION_IN_SECONDS = 20.0

durations = [
    librosa.get_duration(y=x["array"], sr=x["sampling_rate"]) for x in minds["audio"]
]
minds = minds.add_column("duration", durations)
minds = minds.filter(lambda d: d < MAX_DURATION_IN_SECONDS, input_columns=["duration"])
minds = minds.remove_columns(["duration"])

# 3. Extract Whisper features
feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")


def prepare_dataset(example):
    audio = example["audio"]
    if audio["sampling_rate"] != 16000:
        audio_array = librosa.resample(
            audio["array"], orig_sr=audio["sampling_rate"], target_sr=16000
        )
        audio = {"array": audio_array, "sampling_rate": 16000}

    return feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"], padding=True
    )


minds = minds.map(prepare_dataset)
print(minds)

# 4. Plot Mel spectrogram
example = minds[0]
input_features = example["input_features"]

plt.figure(figsize=(12, 4))
librosa.display.specshow(
    np.asarray(input_features[0]),
    x_axis="time",
    y_axis="mel",
    sr=feature_extractor.sampling_rate,
    hop_length=feature_extractor.hop_length,
)
plt.colorbar()
plt.title(f"Intent: {id2label(example['intent_class'])}")
plt.tight_layout()
plt.show()

# 5. Load processor & stream GigaSpeech (requires Hugging Face login & dataset access)
processor = AutoProcessor.from_pretrained("openai/whisper-small")
gigaspeech = load_dataset("speechcolab/gigaspeech", "xs", streaming=True)
gigaspeech_head = list(gigaspeech["train"].take(2))
print(gigaspeech_head)


# 6. Launch Gradio demo last so it doesn't block the pipeline above
def generate_audio():
    sample = minds.shuffle()[0]
    audio = sample["audio"]
    return (audio["sampling_rate"], audio["array"]), id2label(sample["intent_class"])


with gr.Blocks() as demo:
    with gr.Column():
        for _ in range(4):
            audio, label = generate_audio()
            gr.Audio(audio, label=label)

demo.launch()
