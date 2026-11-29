import numpy as np
from sgfmill import sgf
from humansl_core import choose_turns, sgf_xy_to_gtp


def parse_game(text, color):
    game = sgf.Sgf_game.from_bytes(text.encode())
    if game.get_size()!=19:
        raise ValueError('board_size')
    root=game.get_root(); moves=[]; stones=[]
    if root.has_property('AE'):
        raise ValueError('root_AE')
    for prop,col in [('AB','B'),('AW','W')]:
        if root.has_property(prop):
            for pt in root.get(prop):
                stones.append([col,sgf_xy_to_gtp(pt[1],18-pt[0])])
    nodes=list(game.get_main_sequence())
    for node in nodes:
        if len(node)>1:
            raise ValueError('variation')
        if node is not root and any(node.has_property(x) for x in ('AB','AW','AE')):
            raise ValueError('midgame_setup')
        c,pt=node.get_move()
        if c is not None:
            moves.append([c.upper(), 'pass' if pt is None else sgf_xy_to_gtp(pt[1],18-pt[0])])
    # HD is a custom organizer tag, not assumed to synthesize setup stones.
    if not root.has_property('HD'):raise ValueError('HD_missing')
    hd=int(root.get_raw('HD').decode())
    if hd not in (0,1):raise ValueError('unsupported_HD2plus_cohort')
    komi=float(root.get('KM')) if root.has_property('KM') else (0.5 if hd>0 else 6.5)
    turns=choose_turns(moves,color,32,20,200)
    return {'moves':moves,'turns':turns,'initial_stones':stones,'komi':komi,'hd':hd,'target_color':color,
            'initial_black_run':next((i for i,m in enumerate(moves) if m[0]!='B'),len(moves)),
            'root_ab_count':sum(s[0]=='B' for s in stones)}

def human_features(logp, turns):
    a=np.asarray(logp,dtype=np.float64);t=np.asarray(turns)
    if a.ndim!=3 or a.shape[1:]!=(32,6) or t.shape!=a.shape[:2] or len(a)==0:
        raise ValueError('shape')
    valid=t>=0
    if np.any(valid.sum(axis=1)==0) or not np.isfinite(a[valid]).all() or np.any(a[valid]>0):
        raise ValueError('missing/invalid game evidence')
    if not np.isnan(a[~valid]).all():raise ValueError('unmasked invalid positions')
    pergame=np.asarray([x[v].mean(axis=0) for x,v in zip(a,valid)])
    allpos=a[valid];centered=allpos-allpos.mean(axis=1,keepdims=True)
    gamecentered=pergame-pergame.mean(axis=1,keepdims=True)
    wins=np.bincount(np.argmax(pergame,axis=1),minlength=6)/len(a)
    f=np.r_[allpos.mean(axis=0),centered.mean(axis=0),centered.std(axis=0),gamecentered.std(axis=0),wins,
            np.log1p(valid.sum()),np.log1p(len(a)),1-float(valid.sum())/(len(a)*32)]
    assert f.shape==(33,) and np.isfinite(f).all()
    return f
