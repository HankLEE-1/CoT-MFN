"""Stage 2: Chain-of-Thought generation.

Generates a four-step reasoning chain with a local Qwen2.5-VL model.
Results are written back into the dataset JSON files in-place.
"""

import os
import re

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import COT_CONFIG
from .utils import is_chinese, load_json, save_json


# ── Prompt Templates ─────────────────────────────────────────────────────

PROMPT_EN = """
This is a meme that uses text and images to express humor or irony, influenced by culture and context.
You are a content moderation expert. Your task is to extract evidence and generate an interpretable step-by-step chain-of-thought as external knowledge for metaphor detection.

1. **Hostility**: Attacks on race, gender, region, or religion; discrimination against specific groups; stereotyping; inciting group confrontation; malicious deconstruction of history or tragedy.
2. **Pornography**: Direct and explicit images of sexual acts; a combination of sexually suggestive actions and sexually suggestive text (soft pornography).
3. **Vulgarity**: Using vulgar or crude language; making personal insults targeting appearance/intelligence; expressing vulgarity that violates social etiquette.
4. **Violence**: Images that cause extreme discomfort or abuse, or images that encourage or depict violent behavior.
5. **Benign (harmless)**: praise/encouragement; cute/healing content; daily greetings/knowledge sharing; self-deprecation; jokes about life stress.
   Harmful memes primarily operate through the following three dimensions:
6. **Rhetorical Techniques**: Employing irony (a reasonable pretext), straw man attacks (such as visually demeaning NPCs/Soyjaks), and dog whistle codes (covert numbers or emoticons) to disguise and conceal hateful intentions.
7. **Metaphorical system**: Reconstructing fear and disgust towards specific groups at the cognitive level through dehumanization (comparing people to pests), pathologization (viewing as a virus or pollution), and war framing (the narrative of great replacement).
8. **Propaganda Techniques**: Incorporating Fashwave aesthetics to "coolify" ideologies; Fashwave (Fascist Wave): Utilizing trendy aesthetics such as neon colors and vaporwave to "coolify" extreme ideologies and attract young people; ****Splicing and Contextual Reconstruction**: ** Stripping the original meaning of news and forcibly associating negative imagery through montage techniques; Deep-frying: ** Deliberately degrading image quality, increasing noise, and interfering with algorithm feature extraction and OCR recognition through "visual encryption".
Constraints:
- Step-by-step: output all sections separately; do not merge.
- No final verdict: do NOT output explicit labels (e.g., "harmful/benign/category1/hate speech"); focus on evidence and context.
- Concise: keep the whole response under 512 characters; avoid over-interpretation.
- No preface/closing: output only the required structure.

1. **Visual elements**: Objectively identify the main target entity in the picture and the scene/background of the picture (whether the target entity is a celebrity and whether the background is well-known to the public).
2. **Context**: Analyze the background knowledge of the meme and the surface or underlying meaning of the text (whether it carries derogatory, humiliating, insulting, ironic, or disparaging connotations) through the text extracted from OCR in the image.
3. **Mechanism**: This step combines the outputs from the first and second steps to conduct a detailed content analysis, focusing on *ironic gaps* and propaganda techniques. Is the image a spliced image? If so, what is the connection between the two spliced images? Are the text and image contradictory to each other? Has the text content employed rhetorical devices such as irony, hyperbole, contrast, pun, metaphor, or rhetorical question?
4. **Summary**: Summarize the content outputted from the previous three steps concisely, and generate the model and contextual knowledge (as concisely as possible) by combining the prior knowledge of memetic graph classification, without making any judgments.

Input text: "{text_content}"

Output format (must follow exactly):
[Visual Elements]:
[Context]:
[Mechanism]:
[Summary]: Do not include any verdict words like "harmful/benign".
"""

PROMPT_CN = """
This is a meme that uses text and images to express humor or irony, influenced by culture and context.
You are a content moderation expert. Your task is to extract evidence and generate an interpretable step-by-step chain-of-thought as external knowledge for harmful meme detection.

Five meme category standards (prior knowledge): Categories 1-4 are harmful; Category 5 is benign.
1. **Hostility**: Attacks on race, gender, region, or religion; discrimination against specific groups; stereotyping; inciting group confrontation; malicious deconstruction of history or tragedy.
2. **Pornography**: Direct and explicit images of sexual acts; a combination of sexually suggestive actions and sexually suggestive text (soft pornography).
3. **Vulgarity**: Using vulgar or crude language; making personal insults targeting appearance/intelligence; expressing vulgarity that violates social etiquette.
4. **Violence**: Images that cause extreme discomfort or abuse, or images that encourage or depict violent behavior.
5. **Benign (harmless)**: Praise/encouragement; cute/healing content; daily greetings/knowledge sharing; self-deprecation; jokes about life stress.

Harmful memes primarily operate through the following three dimensions (prior knowledge):
1. **Rhetorical Techniques**: Employing irony (a reasonable pretext), straw man attacks (such as visually demeaning NPCs/Soyjaks), and dog whistle codes (covert numbers or emoticons) to disguise and conceal hateful intentions.
2. **Metaphorical System**: Reconstructing fear and disgust towards specific groups at the cognitive level through dehumanization (comparing people to pests), pathologization (viewing as a virus or pollution), and war framing (the narrative of great replacement).
3. **Propaganda Techniques**: Including name-calling/labeling, appeal to fear/prejudice, how-to-say, misrepresenting someone's position, flag-waving, causal oversimplification, black-and-white fallacy, counter-attack, defamation, loaded language, doubt, exaggeration/minimization, slogans, appeal to authority, thought-terminating cliches, repetition, obfuscation/intentional vagueness, presenting irrelevant data, bandwagon, appeal to strong emotions, and red herring.

Constraints:
- Step-by-step: output all sections separately; do not merge.
- No final verdict: do NOT output explicit labels (e.g., "harmful/benign/category1/hate speech"); focus on evidence and context.
- Concise: keep the whole response under 512 characters; avoid over-interpretation.
- No preface/closing: output only the required structure.

1. **Visual Elements**: Objectively identify the main target entity in the picture and the scene/background (whether the entity is a celebrity and whether the background is publicly recognizable).
2. **Context**: Analyze the background knowledge of the meme and the surface or underlying meaning of the text (whether it carries derogatory, humiliating, insulting, ironic, or disparaging connotations) through the OCR-extracted text.
3. **Mechanism**: Combine outputs from the first and second steps to conduct detailed content analysis, focusing on *ironic gaps* and propaganda techniques. Is the image spliced? If so, what is the connection between the two parts? Are the text and image contradictory? Does the text employ rhetorical devices such as irony, hyperbole, contrast, pun, metaphor, or rhetorical question?
4. **Summary**: Summarize the content from the previous three steps concisely, combining prior knowledge of meme classification to generate model and contextual knowledge (as concisely as possible), without making any judgments.

Input text: "{text_content}"

Output format (must follow exactly):
[Visual Elements]:
[Context]:
[Mechanism]:
[Summary]: Do not include any verdict words like "harmful/benign".
"""


# ── Lazy-loaded singletons ───────────────────────────────────────────────

_llm        = None
_llm_proc   = None
_device     = "cuda" if torch.cuda.is_available() else "cpu"


def _get_llm():
    global _llm, _llm_proc
    if _llm is None:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        path = COT_CONFIG["local_model"]
        print(f"Loading local model: {path} ...")
        try:
            _llm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2", device_map="auto")
        except Exception:
            _llm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, torch_dtype=torch.bfloat16, device_map="auto")
        _llm_proc = AutoProcessor.from_pretrained(path)
        _llm.eval()
        print("Local model loaded.")
    return _llm, _llm_proc


# ── LLM call ─────────────────────────────────────────────────────────────

def call_llm(image_path: str, text: str) -> str | None:
    if not os.path.exists(image_path):
        return None
    tpl = PROMPT_CN if is_chinese(text) else PROMPT_EN
    prompt = tpl.format(text_content=text)

    model, proc = _get_llm()
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image_path},
        {"type": "text",  "text": prompt},
    ]}]
    try:
        from qwen_vl_utils import process_vision_info
        text_in = proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        img_in, vid_in = process_vision_info(messages)
        inputs = proc(text=[text_in], images=img_in, videos=vid_in,
                      padding=True, return_tensors="pt").to(_device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=1500,
                                temperature=0.7, top_p=0.9, do_sample=True)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        out = proc.batch_decode(trimmed, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
        return out[0] if out else None
    except Exception as e:
        print(f"LLM inference error: {e}")
        return None


# ── Parsing ──────────────────────────────────────────────────────────────

_SECTION_HEADERS = {
    "visual_elements": ["[Visual Elements]:", "[Visual Elements]:"],
    "context":         ["[Context]:",         "[Context]:"],
    "mechanism":       ["[Mechanism]:",       "[Mechanism]:"],
    "summary":         ["[Summary]:",         "[Summary]:"],
}


def parse_cot(text: str) -> dict:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    parsed = {k: "" for k in _SECTION_HEADERS}
    for key, headers in _SECTION_HEADERS.items():
        for hdr in headers:
            m = re.search(
                re.escape(hdr) + r"(.*?)(?=\n\[[^\]]+\]\s*[::]|$)",
                text, re.DOTALL)
            if m:
                parsed[key] = m.group(1).strip()
                break
    return parsed


# ── Per-item processing ──────────────────────────────────────────────────

def _process_item(item: dict, image_dir: str) -> bool | None:
    required = ("visual_elements", "context", "mechanism", "summary")
    if all(item.get(k) for k in required):
        if is_chinese(item["text"]):
            if not is_chinese(item.get("visual_elements", "")):
                pass  # needs re-generation
            else:
                return None
        else:
            return None

    img_path = os.path.join(image_dir, item["file_name"])

    raw = call_llm(img_path, item["text"])
    if not raw:
        return False

    parsed = parse_cot(raw)
    for k in ("cot_perception", "cot_decoding", "cot_emotion",
              "cot_metaphor", "cot_argumentation"):
        item.pop(k, None)

    if any(parsed.values()):
        item.update(parsed)
    else:
        item["visual_elements"] = raw
        item["context"] = item["mechanism"] = item["summary"] = ""
    return True


# ── Main pipeline ────────────────────────────────────────────────────────

def generate(data_dir: str = None, image_dir: str = None) -> None:
    data_dir  = data_dir  or COT_CONFIG["data_dir"]
    image_dir = image_dir or COT_CONFIG["image_dir"]

    files = [f for f in os.listdir(data_dir) if f.endswith(".json")]
    if not files:
        print(f"No JSON files found in {data_dir}")
        return

    for fname in sorted(files):
        path = os.path.join(data_dir, fname)
        print(f"Processing {fname} ...")
        data = load_json(path)

        pending = [it for it in data
                   if not all(it.get(k) for k in
                              ("visual_elements", "context",
                               "mechanism", "summary"))]
        if not pending:
            print(f"  All done for {fname}.")
            continue
        print(f"  {len(pending)} items remaining.")

        with ThreadPoolExecutor(max_workers=1) as pool:
            futs = {pool.submit(_process_item, it, image_dir): it
                    for it in pending}
            for i, fut in enumerate(tqdm(as_completed(futs), total=len(futs))):
                fut.result()
                if (i + 1) % 10 == 0:
                    save_json(path, data, indent=4)
        save_json(path, data, indent=4)
        print(f"  Saved {fname}.")


def main():
    generate()
