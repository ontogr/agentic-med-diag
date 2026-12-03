CREATE CONSTRAINT iu_radgraph_mention_id IF NOT EXISTS
FOR (m:RadiologyMention) REQUIRE m.id IS UNIQUE;

MATCH (d:Document)
WHERE d.source = $source AND d.external_id IN $study_ids
RETURN d.external_id AS study_id,
       collect(d{.id, .text, .radgraph_run, .radgraph_input_sha256}) AS documents;

UNWIND $studies AS study
MATCH (d:Document {id: study.document_id, source: $source})
WHERE d.external_id = study.study_id AND d.text = study.source_text
  AND (d.radgraph_run IS NULL OR d.radgraph_run = $fingerprint)
  AND (d.radgraph_input_sha256 IS NULL
       OR d.radgraph_input_sha256 = study.input_sha256)
SET d.radgraph_run = $fingerprint,
    d.radgraph_input_sha256 = study.input_sha256,
    d.radgraph_model = $model,
    d.radgraph_revision = $revision,
    d.radgraph_model_input = study.model_input,
    d.radgraph_tokenized_text = study.tokenized_text
WITH d, study
CALL {
    WITH d, study
    UNWIND study.mentions AS mention
    MERGE (m:RadiologyMention {id: mention.id})
    ON CREATE SET m.review_status = 'unreviewed'
    SET m += mention
    MERGE (d)-[:HAS_RADGRAPH_MENTION]->(m)
    RETURN count(m) AS mentions_written
}
CALL {
    WITH study
    UNWIND study.relations AS relation
    MATCH (head:RadiologyMention {id: relation.head_id})
    MATCH (tail:RadiologyMention {id: relation.tail_id})
    MERGE (head)-[r:RADGRAPH_RELATION {id: relation.id}]->(tail)
    ON CREATE SET r.review_status = 'unreviewed'
    SET r.type = relation.type, r.radgraph_run = $fingerprint
    RETURN count(r) AS relations_written
}
RETURN count(d) AS reports, sum(mentions_written) AS mentions,
       sum(relations_written) AS relations;

MATCH (d:Document)
WHERE d.source = $source AND d.external_id IN $study_ids
  AND d.radgraph_run = $fingerprint
WITH collect(d) AS documents
CALL {
    WITH documents
    UNWIND documents AS d
    MATCH (d)-[:HAS_RADGRAPH_MENTION]->(m:RadiologyMention)
    WHERE m.radgraph_run = $fingerprint
    RETURN count(DISTINCT m) AS mentions
}
CALL {
    WITH documents
    UNWIND documents AS d
    MATCH (d)-[:HAS_RADGRAPH_MENTION]->(:RadiologyMention)
          -[r:RADGRAPH_RELATION]->(:RadiologyMention)
    WHERE r.radgraph_run = $fingerprint
    RETURN count(DISTINCT r) AS relations
}
RETURN size(documents) AS reports, mentions, relations;