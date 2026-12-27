def process_data_file(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as file:
        input_lines = file.readlines()

    output_lines = process_data(input_lines)

    with open(output_file, "w", encoding="utf-8") as file:
        file.write("\n".join(output_lines))
    print(f"save to {output_file}")

def process_data(input_lines):
    result = []
    img_id = None
    current_text = []
    current_tags = []

    entity_map = {"PER": "-1", "ORG": "0", "LOC": "1", "OTHER": "2"}

    for line in input_lines:
        if line.startswith("IMGID:"):
            if img_id is not None:
                result.extend(generate_output(current_text, current_tags, img_id, entity_map))
            img_id = line.strip().split(":")[1]
            current_text = []
            current_tags = []
        else:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                word, tag = parts
                current_text.append(word)
                current_tags.append(tag)

    if img_id is not None:
        result.extend(generate_output(current_text, current_tags, img_id, entity_map))

    return result

def generate_output(words, tags, img_id, entity_map):
    output = []
    entities = extract_entities(words, tags)

    for entity_text, entity_type, start, end in entities:
        masked_text = words[:start] + ["$T$"] + words[end:]
        masked_text = "\t".join(masked_text)

        output.append(f"{masked_text}")
        output.append(f"{entity_text}")
        output.append(f"{entity_map[entity_type]}")
        output.append(f"{img_id}")

    return output

def extract_entities(words, tags):
    entities = []
    entity_text = []
    entity_type = None
    start_idx = None

    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if entity_text:
                entities.append((" ".join(entity_text), entity_type, start_idx, i))
            entity_text = [words[i]]
            entity_type = tag[2:]
            start_idx = i
        elif tag.startswith("I-") and entity_type == tag[2:]:
            entity_text.append(words[i])
        else:
            if entity_text:
                entities.append((" ".join(entity_text), entity_type, start_idx, i))
            entity_text = []
            entity_type = None
            start_idx = None

    if entity_text:
        entities.append((" ".join(entity_text), entity_type, start_idx, len(tags)))

    return entities

if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Convert Twitter MNER annotations to four-line records.")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new output file.")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    process_data_file(args.source, args.destination)
