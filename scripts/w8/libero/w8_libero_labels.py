"""Labels of a LIBERO episode prefix, with the source frame of every field (Context-for-VLA). The entry point for the observability audit
(scripts/audit/observability_audit.py); the release builder and the LIBERO eval overlay render exactly these texts.

  episode_labels(instruction, records, levels=('ST', 'STXY'), upto=None)
    -> [{'frame': k, 'texts': {level: prompt}, 'sources': {level: {line: [k]}}} for k in 0..upto]

records = the w8 LIBERO frame records of one episode in order (the offline replay output 'records'; the eval overlay
builds the same record from the live env with w8_libero_state.frame_record). Every line of every level is a function of
frame k alone (the current-oracle annotation of frame k and the segmentation of frame k's two policy cameras), so the
labels of a truncated episode are a prefix of the full episode's labels. Python 3.8, standard library + ladder_text.
"""
import w8_libero_text as T


def episode_labels(instruction, records, levels=("ST", "STXY"), upto=None):
    motion = None
    if "MOT" in levels:
        import w8_libero_motion as motion
    n = len(records) if upto is None else min(len(records), int(upto) + 1)
    out = []
    memory = motion.Memory(instruction) if motion is not None else None
    for k, f in enumerate(records[:n]):
        texts, sources = {}, {}
        if memory is not None:
            memory.update(f)
        for lv in levels:
            if lv == "MOT":
                texts[lv] = T.lines_prompt(instruction, [("motion", motion.motion_text(instruction, f, memory))])
            else:
                texts[lv] = T.render(lv, instruction, f, motion=motion)
            _, lines = T.split_lines(lv, texts[lv])
            sources[lv] = {line: [k] for line in lines}
        out.append({"frame": k, "texts": texts, "sources": sources})
    return out
