# Data

The reference data that bri uses, and how `bri fetch` builds each file from
public releases:

| File | Content | Built with |
|---|---|---|
| `ccd.npz` | bri's copy of the wwPDB Chemical Component Dictionary: every component, released or obsolete, with its type and the bonds between its atoms | `bri fetch ccd`, from [components.cif.gz](https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz) |
| `pdb_entries.txt` | The IDs of all current PDB entries, the experimental structures | `bri fetch pdb`, from RCSB's [holdings](https://data.rcsb.org/rest/v1/holdings/current/entry_ids) |
| `csm_entries.txt` | The IDs of all the computed structure models that RCSB holds, from AlphaFold DB and ModelArchive. Not tracked or shipped (16 MB): build it where it is needed | `bri fetch csm`, from the RCSB search API (query below) |
| `chemical_component_dictionary.json` | One-letter codes of chemical components | taken from the wwPDB CCD |

The entry lists are text files: one ID per line, sorted, after `#` lines that
give the source and the time of the fetch. The commands take them as the
inputs `pdb` and `csm`:

```shell
bri clean pdb -o results/
bri inv csm bri.parquet --start 0 --max-samples 100000
```

The CSM list is the result of this query to
`https://search.rcsb.org/rcsbsearch/v2/query`:

```json
{
  "query": {"type": "terminal", "service": "text"},
  "return_type": "entry",
  "request_options": {
    "results_content_type": ["computational"],
    "results_verbosity": "compact",
    "return_all_hits": true
  }
}
```

Earlier lists were kept in `data_list/`:

- `entry_ids.txt`: the PDB entries as of July 2026 (257,181 entries), the
  original cleaning input;
- `pred_entry_ids_1705.txt`: the computed structure models as of 17 May 2025.
  It held 1,068,577 entries, all of whose 1,070,640 chains passed bri's
  filtering, so their invariants can be computed directly.
