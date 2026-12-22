-- DHRA database schema, as created by ensure_schema() in app.py on an empty database.
-- On an existing database the app only adds the missing tables and columns.
-- Post.confirmation: 0 waiting for review, 1 accepted by expert, 2 returned, 3 rejected, 4 published
-- Summary.status: draft, approved, rejected, replaced (a newer approved one exists), outdated (document resubmitted)

CREATE TABLE `AuditLog` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `created_at` datetime NOT NULL DEFAULT current_timestamp(),
  `actor_email` varchar(255) DEFAULT NULL,
  `actor_role` varchar(20) DEFAULT NULL,
  `action` varchar(50) NOT NULL,
  `target_type` varchar(20) DEFAULT NULL,
  `target_id` varchar(50) DEFAULT NULL,
  `detail` text DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `target_type` (`target_type`,`target_id`),
  KEY `created_at` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
CREATE TABLE `Client` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `name` varchar(255) DEFAULT NULL,
  `affiliation` varchar(255) DEFAULT NULL,
  `email` varchar(255) NOT NULL,
  `password` varchar(255) NOT NULL,
  `role` varchar(20) NOT NULL,
  `confirmation` tinyint(4) NOT NULL DEFAULT 0,
  `expertise` varchar(500) DEFAULT NULL,
  `created_at` datetime DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
CREATE TABLE `Post` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `email` varchar(255) DEFAULT NULL,
  `category` varchar(255) DEFAULT NULL,
  `type` varchar(255) DEFAULT NULL,
  `title` varchar(500) DEFAULT NULL,
  `startDate` varchar(50) DEFAULT NULL,
  `endDate` varchar(50) DEFAULT NULL,
  `location` varchar(500) DEFAULT NULL,
  `mLink` text DEFAULT NULL,
  `dLink` text DEFAULT NULL,
  `abstract` text DEFAULT NULL,
  `coAuthors` text DEFAULT NULL,
  `reference` text DEFAULT NULL,
  `confirmation` tinyint(4) NOT NULL DEFAULT 0,
  `r_comments` text DEFAULT NULL,
  `created_at` datetime DEFAULT NULL,
  `updated_at` datetime DEFAULT NULL,
  `reviewed_by` varchar(255) DEFAULT NULL,
  `reviewed_at` datetime DEFAULT NULL,
  `published_by` varchar(255) DEFAULT NULL,
  `published_at` datetime DEFAULT NULL,
  `file_path` varchar(500) DEFAULT NULL,
  `file_sha256` char(64) DEFAULT NULL,
  `file_size` bigint(20) DEFAULT NULL,
  `file_saved_at` datetime DEFAULT NULL,
  `provenance` text DEFAULT NULL,
  `rights` varchar(255) DEFAULT NULL,
  `doc_language` varchar(50) DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
CREATE TABLE `Summary` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `post_id` int(11) NOT NULL,
  `language` varchar(5) NOT NULL,
  `summary_text` text NOT NULL,
  `status` varchar(10) NOT NULL DEFAULT 'draft',
  `model` varchar(100) DEFAULT NULL,
  `prompt_version` varchar(50) DEFAULT NULL,
  `source_chars` int(11) DEFAULT NULL,
  `chunks_used` int(11) DEFAULT NULL,
  `chunks_total` int(11) DEFAULT NULL,
  `created_at` datetime NOT NULL DEFAULT current_timestamp(),
  `reviewed_by` varchar(255) DEFAULT NULL,
  `reviewed_at` datetime DEFAULT NULL,
  `edited_by_reviewer` tinyint(4) NOT NULL DEFAULT 0,
  PRIMARY KEY (`id`),
  KEY `post_id` (`post_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- Optional hosting table, created by the application only when STORAGE_BACKEND=database
-- (PDF copies kept inside the database in 1 MB pieces):
-- CREATE TABLE `DocumentChunk` (
--   `post_id` int NOT NULL,
--   `seq` int NOT NULL,
--   `data` mediumblob NOT NULL,
--   PRIMARY KEY (`post_id`,`seq`)
-- );
