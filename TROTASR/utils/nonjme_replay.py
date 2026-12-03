"""Exact nominal reuse for fixed-population low-dM background histograms."""
import awkward as ak
import numpy as np
from collections import defaultdict

from .corrections import nonjme_event_views
from .shape_kinematics import varied_view, rebuild
from .systematic_views import anchored_endpoints
from .trota_friend import ResolvedFriendRows


def pooled_passers(chunks, limit=1536):
    """Amortize dispatch over selected MC rows. The 8192-row ROOT reads do not change."""
    def flush(parts):
        if len(parts)==1:
            return parts[0]
        events=ak.concatenate([a for a,_ in parts],axis=0)
        friends=[f for _,f in parts]
        counts=np.concatenate([f._counts for f in friends])
        rows=[]
        for f in friends:
            starts=f._offsets[f._rows]
            offsets=np.r_[0,np.cumsum(f._counts,dtype=np.intp)]
            rows.append(np.arange(offsets[-1])+np.repeat(starts-offsets[:-1],f._counts))
        columns=tuple(np.concatenate([f._columns[j][ix] for f,ix in zip(friends,rows)])
                      for j in range(len(friends[0]._columns)))
        keys=tuple(np.concatenate([f._keys[j][f._rows] for f in friends]) for j in (0,1))
        return events,ResolvedFriendRows(keys,np.r_[0,np.cumsum(counts,dtype=np.intp)],columns)
    parts=[]; n=0
    for events,friend in chunks:
        if not friend.matches_rows(events['file_id'],events['entry']):
            raise ValueError('Cannot pool unaligned nominal friends')
        # Pack only survivors: a slice may otherwise pin an entire large source basket.
        pack=getattr(ak,'to_packed',None) or ak.packed
        offset=0
        while offset<len(events):
            stop=min(len(events),offset+limit-n)
            take=slice(offset,stop)
            parts.append((pack(events[take]),friend.select_rows(take)))
            n+=stop-offset;offset=stop
            if n==limit or len(parts)>=16:
                yield flush(parts)
                parts=[];n=0
    if parts:
        yield flush(parts)


def primitive(a):
    form=ak.to_layout(a).form
    while hasattr(form,'content'):
        form=form.content
    return np.dtype(form.primitive) if hasattr(form,'primitive') else np.asarray(ak.flatten(a,axis=None)).dtype


def changed_views(central, changes, year):
    """Vectorize object rebuild for compatible endpoint dtypes without padding unchanged events."""
    batches=defaultdict(list)
    for updates,mask,label in changes:
        ix=np.flatnonzero(mask)
        if ix.size:
            signature=tuple((k,primitive(v)) for k,v in updates.items())
            batches[signature].append((label,ix,updates))
    dtypes={k:primitive(central[k]) for k in central.fields}
    for signature,parts in batches.items():
        # Bound transient wide arrays, even when the whole group is affected.
        for start in range(0,len(parts),2):
            group=parts[start:start+2]
            rows=np.concatenate([ix for _,ix,_ in group])
            selected=central[rows]
            fields={k:selected[k] for k in selected.fields}
            for key,_ in signature:
                fields[key]=ak.concatenate([updates[key][ix] for _,ix,updates in group])
            view=rebuild(fields,objects_only=True,year=year)
            columns={}
            for name in view.fields:
                val=view[name]
                columns[name]=(ak.values_astype(val,dtypes[name]) if name in dtypes
                               and primitive(val)!=dtypes[name] else val)
            view=ak.Array(columns)
            offset=0
            for label,ix,_ in group:
                yield view[offset:offset+len(ix)],ix,label
                offset+=len(ix)


def nominal_groups(masks, size):
    """Each row belongs to exactly one group; each shift either reuses it or recalculates it."""
    bits = np.zeros(size, dtype=np.uint32)
    for j, (_, mask) in enumerate(masks):
        if mask.shape != (size,) or mask.dtype != bool or j >= 32:
            raise ValueError('Invalid non-JME change mask')
        bits |= mask.astype(np.uint32) << j
    for code in np.unique(bits):
        yield np.flatnonzero(bits == code), tuple(label for j,(label,_) in enumerate(masks)
                                                  if not (int(code) & (1 << j)))


class SparseReplay:
    """Group only the nominal pass. Process the changed rows together once per endpoint."""
    def __init__(self, chunks, year, audit, endpoints):
        self.chunks, self.year, self.audit = chunks, year, audit
        self.shifts = tuple(e for e in endpoints if e != 'nominal')

    def remember(self, reference):
        keys, regions = reference
        if any(not np.array_equal(v[self.rows], k) for v,k in zip(self.keys,keys)):
            raise ValueError('Misaligned sparse nominal rows')
        for region,(low,nb) in regions.items():
            dest = self.regions.setdefault(region, (np.zeros(len(self.keys[0]),bool),
                                                   np.zeros(len(self.keys[0]),dtype=nb.dtype)))
            dest[0][self.rows], dest[1][self.rows] = low, nb

    def reference(self):
        return (tuple(k[self.rows] for k in self.keys),
                {r:(m[self.rows],n[self.rows]) for r,(m,n) in self.regions.items()})

    def target(self, parent):
        if len(self.labels) == 1:
            return parent
        # Isolate this group's additions, not the accumulated file. All of
        # these rows have exactly the same response as nominal for the aliases.
        return dict(parent, histograms={}, physical_histograms={},
                    audit=dict(parent['audit'], chunks=[], weights=[], migrations={}, events_read=0))

    def commit(self, part, parent):
        if part is parent:
            return
        from ..workflows.merge_nominal import merge_histograms, merge_counters
        audit = parent['audit']
        audit['events_read'] += part['audit']['events_read']
        for key in ('histograms', 'physical_histograms'):
            for mode, views in part[key].items():
                target = parent[key].setdefault(mode, {})
                nominal = views['nominal']
                # The joint SR/CR transfer observable is deliberately nominal-only.
                shifted = nominal
                if key == 'histograms' and 'SR' in nominal:
                    shifted = dict(nominal, SR={cat:{sample:{k:v for k,v in obs.items()
                                           if k != 'gnn_cr_sr_recoil'} for sample,obs in samples.items()}
                                           for cat,samples in nominal['SR'].items()})
                for label in self.labels:
                    merge_histograms(target.setdefault(label,{}), nominal if label=='nominal' else shifted)
        for label in self.labels:
            for key in ('chunks','weights'):
                audit[key].extend(dict(item,endpoint=label) for item in part['audit'][key])
            target = (audit['migrations'] if label=='nominal' else
                      audit.setdefault('shape_migrations',{}).setdefault(label,{}))
            merge_counters(target,part['audit']['migrations'])

    def __iter__(self):
        for raw, friend in pooled_passers(self.chunks):
            central = varied_view(raw, anchored_endpoints(raw, self.year, nominal_only=True)['nominal'],
                                  year=self.year)
            self.keys = tuple(np.asarray(central[k]) for k in ('file_id','entry'))
            self.regions = {}
            changes = list(nonjme_event_views((central,), self.year, friend, self.audit,
                                              self.shifts, deltas_only=True))
            masks = [(label, mask) for _,mask,label in changes]
            for self.rows, aliases in nominal_groups(masks, len(central)):
                self.labels = ('nominal', *aliases)
                yield central[self.rows], friend.select_rows(self.rows), 'nominal'
            for varied,self.rows,label in changed_views(central,changes,self.year):
                self.labels = (label,)
                yield varied, friend.select_rows(self.rows), label
