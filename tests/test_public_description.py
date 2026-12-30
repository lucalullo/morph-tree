"""Installed Markdown description integrity and authorized revision, without new training."""
import email.policy,hashlib,importlib.metadata,json,unittest
from email.parser import Parser
from pathlib import Path
import morphtree

class PublicDescription(unittest.TestCase):
    def contract(self):return json.loads((Path(morphtree.__file__).parent/'_experimental/manifest.json').read_text('utf8'))['public_description']
    def test_installed_description_matches_source_contract(self):
        text=importlib.metadata.distribution('morphtree').read_text('METADATA')
        body=Parser(policy=email.policy.compat32).parsestr(text).get_payload()
        self.assertEqual(hashlib.sha256(body.replace('\r\n','\n').encode('utf8')).hexdigest(),self.contract()['normalized_description_sha256'])
    def test_explicit_markdown_content_type(self):
        self.assertEqual(importlib.metadata.metadata('morphtree')['Description-Content-Type'],'text/markdown')
    def test_source_revision_authority_is_recorded(self):
        c=self.contract()
        self.assertEqual(c['source'],'README.md')
        self.assertRegex(c['README_sha256'],r'^[0-9a-f]{64}$')
        self.assertTrue(c['README_modified_by_agent'])
        self.assertEqual(c['source_revision_authorization'],'OWNER_PRIVATE_TECHNICAL_SCOPE_C_230')
        self.assertEqual(c['authorization_sha256'],hashlib.sha256(b'TECHNICAL_SCOPE_C_230_NO_UPLOAD'+bytes([10])).hexdigest())
        self.assertTrue(c['source_owner_review_pending'])
        self.assertFalse(c['publication_authorized_by_scope'])
        self.assertEqual(c['source_revision_scope'],'TECHNICAL_SCOPE_C_230_NO_UPLOAD')
        self.assertNotEqual(c['README_sha256'],c['previous_description']['README_sha256'])
        # Check the earlier editorial authority only for its own original bytes.
        c=c['previous_description']
        self.assertEqual(c['source_revision_authorization'],'OWNER_6A867D8B_PRIVATE_2_2_0_COMPLETION')
        self.assertEqual(c['authorization_sha256'],'d978e6359a331c2829a253090b292badfd2422b822efcc50ccd9e0b89c8c85cf')
        self.assertTrue(c['source_owner_review_pending'])
if __name__=='__main__':unittest.main()
