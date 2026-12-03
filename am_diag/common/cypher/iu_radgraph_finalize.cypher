// query: version
RETURN gds.version() AS version;

// query: documents
MATCH (d:Document {source: $source})
RETURN count(d) AS reports,
       count(CASE WHEN d.radgraph_run = $run THEN d END) AS matching_reports;

// query: mentions
MATCH (d:Document {source: $source, radgraph_run: $run})
      -[:HAS_RADGRAPH_MENTION]->(m:RadiologyMention)
RETURN DISTINCT m.id AS id, d.external_id AS document_study,
       m.study_id AS study_id, m.radgraph_run AS run, m.text AS text,
       m.kind AS kind, m.assertion AS assertion,
       m.is_measurement AS measurement, m.raw_label AS raw_label;

// query: relations
MATCH (d:Document {source: $source, radgraph_run: $run})
      -[:HAS_RADGRAPH_MENTION]->(head:RadiologyMention)
      -[r:RADGRAPH_RELATION]->(tail:RadiologyMention)
RETURN DISTINCT r.id AS id, head.id AS head, tail.id AS tail,
       r.type AS type, r.radgraph_run AS run;

// query: project
UNWIND $rows AS row
WITH gds.graph.project(
    $name, row.source, row.target,
    {relationshipProperties: {weight: row.weight}},
    {undirectedRelationshipTypes: ['*'], readConcurrency: 1}
) AS g
RETURN g.nodeCount AS nodes, g.relationshipCount AS relationships;

// query: leiden
CALL gds.leiden.mutate($name, {
    mutateProperty: 'community', relationshipWeightProperty: 'weight',
    randomSeed: $seed, concurrency: 1
})
YIELD communityCount, modularity
RETURN communityCount AS communities, modularity;

// query: assignments
CALL gds.graph.nodeProperty.stream($name, 'community')
YIELD nodeId, propertyValue
RETURN nodeId AS node, toInteger(propertyValue) AS community;

// query: drop
CALL gds.graph.drop($name, false) YIELD graphName RETURN graphName;

// query: schema
CREATE CONSTRAINT iu_radgraph_community_id IF NOT EXISTS
FOR (c:RadiologyCommunity) REQUIRE c.id IS UNIQUE;

// query: clear
MATCH (c:RadiologyCommunity {scope: $scope, radgraph_run: $run})
DETACH DELETE c;

// query: communities
UNWIND $records AS row
MERGE (c:RadiologyCommunity {id: row.id})
SET c += row
RETURN count(c) AS written;

// query: memberships
UNWIND $records AS row
MATCH (m:RadiologyMention {id: row.mention})
MATCH (c:RadiologyCommunity {id: row.community})
MERGE (m)-[:IN_RADGRAPH_COMMUNITY]->(c)
RETURN count(*) AS linked;

// query: verify
MATCH (d:Document {source: $source, radgraph_run: $run})
      -[:HAS_RADGRAPH_MENTION]->(m:RadiologyMention)
OPTIONAL MATCH (m)-[r:IN_RADGRAPH_COMMUNITY]->
    (c:RadiologyCommunity {scope: $scope, radgraph_run: $run})
RETURN count(DISTINCT c) AS communities, count(DISTINCT r) AS memberships,
       count(DISTINCT CASE WHEN c IS NOT NULL THEN m END) AS assigned_mentions;