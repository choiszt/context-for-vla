"""Pure, reversible presentation of the already published displacement text.

Variant selection hashes ONLY the original prompt, not hidden state, episode
identity, future frames, time or history. An identical original prompt always
has the identical expansion. This cannot add decision information to the input.
"""
import functools
import hashlib
import json
from pathlib import Path
import re
import string

VERSION = 'c4c10-length-text-v1'
TABLE_NAME = 'c4c10-length-l4-table-v1.json'
MARKER = '\ndisplacement: '
AXES = (('forward', 'back'), ('left', 'right'), ('up', 'down'))


def original_value(parts):
    if not parts: return 'stay at the target'
    chunks=[str(d)+' cm '+a for d,a in parts]
    return 'move '+(', '.join(chunks[:-1])+' and '+chunks[-1] if len(chunks)>1 else chunks[0])


def parse_original(value):
    if value=='stay at the target': return ()
    parts=tuple((int(d),a) for d,a in re.findall(r'([0-9]+) cm (forward|back|left|right|up|down)',value))
    if not parts or original_value(parts)!=value: raise ValueError('noncanonical baseline displacement')
    axis=[next(i for i,aa in enumerate(AXES) if a in aa) for _,a in parts]
    if axis!=sorted(set(axis)) or any(d<2 for d,_ in parts):
        raise ValueError('duplicate/out-of-order axis or subthreshold integer')
    return parts


def split_original(prompt):
    if prompt.count(MARKER)>1: raise ValueError('multiple displacement fields')
    if MARKER not in prompt:
        if '\n' in prompt or not prompt.strip(): raise ValueError('unexpected baseline field')
        return prompt,None
    instruction,value=prompt.split(MARKER)
    if '\n' in instruction or not instruction.strip(): raise ValueError('invalid instruction')
    return instruction,parse_original(value)


class TemplateTable:
    def __init__(self,path):
        self.path=Path(path);data=self.path.read_bytes();self.sha256=hashlib.sha256(data).hexdigest()
        obj=json.loads(data)
        if obj['status']!='reviewed_template_candidates': raise ValueError('unreviewed templates')
        self.templates=obj['templates'];self.patterns={};self.reader=string.Formatter()
        if set(self.templates)!={'move1','move2','move3','stay'}: raise ValueError('template kinds differ')
        for kind,variants in self.templates.items():
            n=0 if kind=='stay' else int(kind[-1]);expected={k+str(i) for i in range(1,n+1) for k in ('D','A')}
            if len(variants)<8 or len(variants)!=len(set(variants)):raise ValueError('eight distinct versions required')
            for j,template in enumerate(variants):
                names=[];pattern=[]
                if '\n' in template or ':' in template: raise ValueError('invalid field text')
                for literal,field,spec,conversion in self.reader.parse(template):
                    pattern.append(re.escape(literal))
                    if field is not None:
                        if spec or conversion or field not in expected:raise ValueError('unexpected slot')
                        names.append(field)
                        pattern.append('(?P<'+field+'>'+('[0-9]+' if field[0]=='D' else 'forward|back|left|right|up|down')+')')
                if len(names)!=len(expected) or set(names)!=expected:raise ValueError('missing/repeated slot')
                self.patterns[kind,j]=re.compile(''.join(pattern))

    def expand(self,prompt):
        instruction,parts=split_original(prompt)
        if parts is None:return prompt
        kind='move'+str(len(parts)) if parts else 'stay'
        j=int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8],'big')%len(self.templates[kind])
        slots={k+str(i):v for i,(d,a) in enumerate(parts,1) for k,v in (('D',str(d)),('A',a))}
        result=instruction+MARKER+self.templates[kind][j].format(**slots)
        return result

    def decode(self,prompt):
        if MARKER not in prompt:
            split_original(prompt)
            return prompt
        if prompt.count(MARKER)!=1:raise ValueError('duplicate field')
        instruction,text=prompt.split(MARKER);matches=[]
        for (kind,j),pattern in self.patterns.items():
            m=pattern.fullmatch(text)
            if m:
                n=0 if kind=='stay' else int(kind[-1]);d=m.groupdict()
                parts=tuple((int(d['D'+str(i)]),d['A'+str(i)]) for i in range(1,n+1))
                original=instruction+MARKER+original_value(parts)
                split_original(original)
                matches.append(original)
        if len(matches)!=1:raise ValueError('expansion not uniquely decodable')
        return matches[0]


@functools.lru_cache(maxsize=1)
def default_table():return TemplateTable(Path(__file__).with_name(TABLE_NAME))


def expand(prompt):return default_table().expand(prompt)
def decode(prompt):return default_table().decode(prompt)
