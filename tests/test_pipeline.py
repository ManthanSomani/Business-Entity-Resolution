import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from er.common import ROOT
from er.retrieval import make_candidates
from er.predict import export_candidates
from er.metrics import write_match_sets
from er.audit import audit


class PipelineTests(unittest.TestCase):
    def test_retrieval_export_and_validation(self):
        with tempfile.TemporaryDirectory(prefix='er_smoke_') as directory:
            root=Path(directory)
            data=root/'data'
            data.mkdir()
            (root/'cache').mkdir()
            sources={
                1:[('S1-a','acme robotics incorporated','10 oak street'),
                   ('S1-b','lonely bakery','20 elm lane')],
                2:[('S2-a','acme robotics incorporated',''),
                   ('S2-b','another company','10 oak street')],
                3:[('S3-a','robotics acme incorporated','10 oak st')],
            }
            for source,records in sources.items():
                table=pa.Table.from_pylist([
                    dict(id=i,name=n,address=a,raw_name=n,raw_address=a,country='US',source=source)
                    for i,n,a in records])
                pq.write_table(table,data/f'test_source{source}.parquet')
                with (data/f'test_source{source}.tsv').open('w',encoding='utf-8',newline='') as stream:
                    stream.write('entity_id\tbusiness_name\tbusiness_address\tcountry\n')
                    for i,n,a in records:
                        stream.write(f'{i}\t{n}\t{a}\tUS\n')
            queries=data/'test_source1.parquet'
            candidates=root/'candidates.parquet'
            with patch('er.retrieval.ROOT',root):
                # max_df=0 disables every rare-token key: whole-name rescue
                # must still retrieve the exact and reordered true matches.
                make_candidates(queries,candidates,split='test',strategy='v3',max_df=0)
            pairs={(r['qid'],r['tid']) for r in pq.read_table(candidates).to_pylist()}
            self.assertIn(('S1-a','S2-a'),pairs)
            self.assertIn(('S1-a','S3-a'),pairs)
            export_candidates(queries,candidates,root/'candidate_pairs.tsv')
            write_match_sets(root/'matching_results.tsv',['S1-a','S1-b'],{'S1-a':{'S2-a','S3-a'}})
            self.assertTrue(audit(root,data)['passed'])
            # The optional organizer utility comes from the private challenge ZIP.
            validator = ROOT / 'data/utils/validate_submission.py'
            if validator.is_file():
                spec = importlib.util.spec_from_file_location('organizer_validator', validator)
                organizer = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(organizer)
                errors, warnings = organizer.validate(
                    str(root/'matching_results.tsv'), str(root/'candidate_pairs.tsv'),
                    str(data), check_ids=True)
                self.assertEqual(errors, [])
                self.assertEqual(warnings, [])
            # A real target ID outside this entity's candidate set must fail.
            write_match_sets(root/'matching_results.tsv',['S1-a','S1-b'],{'S1-b':{'S2-a'}})
            self.assertFalse(audit(root,data)['passed'])

    def test_character_minhash_recovers_misspelling_without_token_overlap(self):
        with tempfile.TemporaryDirectory(prefix='er_char_') as directory:
            root=Path(directory)
            data=root/'data'
            data.mkdir()
            (root/'cache').mkdir()
            rows={1:[('S1-a','church neufeld inc')],2:[('S2-a','church neuhfedl inc')],3:[]}
            for source,records in rows.items():
                pq.write_table(pa.Table.from_pylist([
                    dict(id=i,name=n,address='',raw_name=n,raw_address='',country='US',source=source)
                    for i,n in records], schema=pa.schema([
                        ('id',pa.string()),('name',pa.string()),('address',pa.string()),
                        ('raw_name',pa.string()),('raw_address',pa.string()),
                        ('country',pa.string()),('source',pa.int64())])),data/f'test_source{source}.parquet')
            candidates=root/'chars.parquet'
            with patch('er.retrieval.ROOT',root):
                make_candidates(data/'test_source1.parquet',candidates,split='test',strategy='v4',max_df=0)
            pairs={(r['qid'],r['tid']) for r in pq.read_table(candidates).to_pylist()}
            self.assertIn(('S1-a','S2-a'),pairs)


if __name__=='__main__':
    unittest.main()
