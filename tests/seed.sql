-- Stand-in for a version 1 database: old table shapes, plain-text passwords, old status values.
-- Loaded before each test run. WARNING: drops the DHRA tables in the database it is run against.
DROP TABLE IF EXISTS Client, Post, AuditLog, Summary, DocumentChunk;
CREATE TABLE Client (name VARCHAR(100), affiliation VARCHAR(200), email VARCHAR(100), password VARCHAR(50), role VARCHAR(20), confirmation INT);
CREATE TABLE Post (id INT AUTO_INCREMENT PRIMARY KEY, email VARCHAR(100), category VARCHAR(100), type VARCHAR(100), title VARCHAR(300), startDate VARCHAR(20), endDate VARCHAR(20), location VARCHAR(200), mLink TEXT, dLink TEXT, abstract TEXT, coAuthors TEXT, reference TEXT, confirmation INT, r_comments TEXT) DEFAULT CHARSET=utf8mb4;
INSERT INTO Client VALUES ('Old Researcher','JnU','old@x.org','oldpass12','researcher',1),('Old Expert','DU','exp@x.org','exppass12','expert',1),('Waiting','X','wait@x.org','waitpass1','researcher',0);
INSERT INTO Post (email,category,type,title,startDate,endDate,location,dLink,abstract,confirmation) VALUES
 ('old@x.org','Liberation Movement','Liberation Movement','Old accepted record','1971-03-26','1971-12-16','Dhaka','https://drive.google.com/file/d/ABC123/view?usp=drive_link','Old abstract about 1971.',1),
 ('old@x.org','Language Movement','Language Movement','ভাষা আন্দোলনের দলিল','1952-02-21','','Dhaka','https://drive.google.com/file/d/DEF456/view','বাংলা সারাংশ',1),
 ('old@x.org','Liberation Movement','Monsoon Revolution','Pending one','2024-07-16','','Rangpur','https://drive.google.com/file/d/GHI789/view','pending',0);
