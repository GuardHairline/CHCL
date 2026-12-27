def decode_mate(label_ids):

    if isinstance(label_ids, list) and len(label_ids) > 0 and isinstance(label_ids[0], list):

        label_ids = [item for sublist in label_ids for item in sublist]

    label_ids = [int(label) if isinstance(label, (int, float)) else label for label in label_ids]

    aspects = set()
    start = None
    for i, label in enumerate(label_ids):
        if label == 1:

            if start is not None:
                aspects.add((start, i-1))

            start = i
        elif label == 2:

            pass
        else:

            if start is not None:
                aspects.add((start, i-1))
                start = None

    if start is not None:
        aspects.add((start, len(label_ids)-1))

    return aspects

def decode_mner(label_ids):

    if isinstance(label_ids, list) and len(label_ids) > 0 and isinstance(label_ids[0], list):

        label_ids = [item for sublist in label_ids for item in sublist]

    label_ids = [int(lab) if isinstance(lab, (int, float)) else lab for lab in label_ids]

    chunks = set()
    start = None
    current_type = None

    for i, lab in enumerate(label_ids):
        if lab == 0:

            if start is not None:

                chunks.add((start, i - 1, current_type))
                start, current_type = None, None
        else:

            if lab % 2 == 1:

                if start is not None:
                    chunks.add((start, i - 1, current_type))
                start_type = (lab - 1) // 2
                start = i
                current_type = start_type
            else:

                i_type = (lab - 2) // 2
                if current_type != i_type:

                    if start is not None:
                        chunks.add((start, i - 1, current_type))
                    start = i
                    current_type = i_type

    if start is not None:
        chunks.add((start, len(label_ids) - 1, current_type))

    return chunks

def decode_mabsa(label_ids):

    if isinstance(label_ids, list) and len(label_ids) > 0 and isinstance(label_ids[0], list):

        label_ids = [item for sublist in label_ids for item in sublist]

    label_ids = [int(lab) if isinstance(lab, (int, float)) else lab for lab in label_ids]

    aspects = set()
    start = None
    current_sent = None

    def label2sent(lab):

        if lab in [1,2]:
            return -1
        elif lab in [3,4]:
            return 0
        elif lab in [5,6]:
            return 1
        return None

    for i, lab in enumerate(label_ids):
        if lab == 0:

            if start is not None:

                aspects.add((start, i-1, current_sent))
                start, current_sent = None, None
        else:

            is_b = (lab % 2 == 1)
            sent = label2sent(lab)
            if is_b:

                if start is not None:
                    aspects.add((start, i-1, current_sent))
                start = i
                current_sent = sent
            else:

                if current_sent != sent:
                    if start is not None:
                        aspects.add((start, i-1, current_sent))
                    start = i
                    current_sent = sent

    if start is not None:
        aspects.add((start, len(label_ids)-1, current_sent))

    return aspects
