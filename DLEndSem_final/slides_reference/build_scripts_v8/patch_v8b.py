
import re
P = '/workspace/slides/peft-final-v8/'
def sub(fn, a, b):
    s = open(P + fn).read(); assert a in s, (fn, a[:40]); open(P + fn, 'w').write(s.replace(a, b))
R = "{min(lowad_t):.0f}–{max(lowad_t):.0f}"
NEW = "{(f'{min(lowad_t):.0f}–{max(lowad_t):.0f}' if round(min(lowad_t)) != round(max(lowad_t)) else f'about {min(lowad_t):.0f}')}"
sub('compare_fill.py', 'low-rank and adapters keep ' + R + '"', 'low-rank and adapters keep ' + NEW + '"')
sub('final_fill.py', 'low-rank and adapters still keep ' + R + '"', 'low-rank and adapters still keep ' + NEW + '"')
sub('compare_fill.py', 'f"r={min(rp)} {rp[min(rp)]:.1f}, r={bp} {rp[bp]:.1f} (best), r={max(rp)} {rp[max(rp)]:.1f}."',
    '", ".join([f"r={min(rp)} {rp[min(rp)]:.1f}"] + ([f"r=8 {rp[8]:.1f}"] if 8 in rp and 8 not in (min(rp), bp) else []) + [f"r={bp} {rp[bp]:.1f} (best)"] + ([f"r={max(rp)} {rp[max(rp)]:.1f}"] if max(rp) != bp else [])) + "."')
sub('final_fill.py', "f\"{'No' if rem == 0 else rem} adapters removed on any dataset\"", "f\"{'No' if rem == 0 else rem} adapter{'' if rem == 1 else 's'} removed on any dataset\"")
sub('compare_fill.py', "Scores are test-set results; each technique's learning rate was picked on validation data.", "Scores are test-set results; each technique's learning rate was picked earlier on validation data and reused unchanged on all 4 tasks.")
print('ok')
