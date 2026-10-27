#!/usr/bin/env python3
"""Character identification with Gemini 2.5 Flash on 16 sampled chapters per novel.

Each sampled chapter is sent with the system prompt in
prompts/0325_character_extraction.txt and a JSON schema
asking for every character's canonical name, aliases, gender and first-person
narrator flag. A chapter that returns no content after five attempts (the
model occasionally refuses) is replaced by another chapter of the same novel.

Reads  $WEBNOVELS_TEXT_DIR/chapters/<title>_chapters/<i>.txt
Writes $WEBNOVELS_TEXT_DIR/gemini/<title>/<i>.json

    python code/preprocessing/process_texts.py 难哄 天官赐福
"""

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Literal

import openai
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, TEXT_DIR  # noqa: E402

CHAPTER_DIR = TEXT_DIR / 'chapters'
OUTPUT_DIR = TEXT_DIR / 'gemini'
PROMPT_FP = BASE / 'prompts' / '0325_character_extraction.txt'
MODEL = os.environ.get('GEMINI_MODEL', 'google.gemini-2.5-flash')
K_CHAPTERS = 16
SEED = 81
MAX_ATTEMPTS = 5


class Character(BaseModel):
    """One character in the response schema."""
    canonical_name: str = Field(
        ...,
        description="角色正式名（最具辨识性或最高频的专有称呼）"
    )
    aliases: List[str] = Field(
        default_factory=list,
        description="角色的其他专有称呼（名、字、号、昵称、头衔等）；不含正式名、描述性称谓或人称代词；若无则为空列表"
    )
    gender: Literal["男", "女", "其他", "未知"] = Field(
        ...,
        description="角色性别"
    )
    is_first_person_narrator: bool = Field(
        default=False,
        description="该角色是否是本章第一人称叙述者（叙事文本中的\"我\"指代该角色）；每章最多一个为true"
    )


class ChapterCharacters(BaseModel):
    """Response schema for one chapter."""
    characters: List[Character] = Field(
        ...,
        description="本章登场角色"
    )


def annotate_chapter(fp, system_prompt, client):
    """Raw JSON for one chapter, or None if every attempt returns no content."""
    user_prompt = Path(fp).read_text()
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "character_label",
                    "schema": ChapterCharacters.model_json_schema()
                }
            }
        )
        choice = response.choices[0]
        if choice.message.content is not None:
            return choice.message.content
        print(f'  [WARN] attempt {attempt}/{MAX_ATTEMPTS}: empty response for {fp.name} '
              f'(finish_reason={choice.finish_reason}, '
              f'refusal={getattr(choice.message, "refusal", None)})')
        if attempt < MAX_ATTEMPTS:
            time.sleep(10 * attempt)
    return None


def process_one_text(title, client, system_prompt, k=K_CHAPTERS):
    """Annotate k randomly sampled chapters of one novel, resuming from any
    chapters already written and replacing chapters that return nothing."""
    chapter_dp = CHAPTER_DIR / f'{title}_chapters'
    res_dp = OUTPUT_DIR / title
    res_dp.mkdir(parents=True, exist_ok=True)
    completed = set(os.listdir(res_dp))
    all_chapters = [fn for fn in os.listdir(chapter_dp) if not fn.startswith('.')]
    if not all_chapters:
        print(f'  [WARN] no chapter files in {chapter_dp}')
        return

    k = min(k, len(all_chapters))
    queue = random.sample(all_chapters, k=k)
    pool = [fn for fn in all_chapters if fn not in set(queue)]
    random.shuffle(pool)

    done = sum(1 for fn in queue if fn[:-4] + '.json' in completed)
    idx = 0
    while idx < len(queue) and done < k:
        fn = queue[idx]
        idx += 1
        if fn[:-4] + '.json' in completed:
            continue
        print('processing', fn)
        raw = annotate_chapter(chapter_dp / fn, system_prompt, client)
        if raw is None:
            if pool:
                queue.append(pool.pop(0))
                print(f'  no content for {fn}; resampling {queue[-1]}')
            else:
                print(f'  no content for {fn}; no chapters left to resample')
            continue
        with open(res_dp / f'{fn[:-4]}.json', 'w', encoding='utf-8') as f:
            json.dump(json.loads(raw), f, ensure_ascii=False, indent=2)
        done += 1
    print(f'  {title}: annotated {done}/{k} chapters')


def main():
    """Annotate the novels named on the command line."""
    client = openai.OpenAI()  # reads OPENAI_API_KEY and OPENAI_BASE_URL
    system_prompt = PROMPT_FP.read_text()
    for title in sys.argv[1:]:
        # Seeded per novel so each novel's chapter sample is reproducible.
        random.seed(SEED)
        print('processing', title)
        process_one_text(title, client, system_prompt)


if __name__ == '__main__':
    main()
