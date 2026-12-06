import numpy as np

import config
from embedder import PLIPEmbedder
from vector_db import VectorDatabase


def _minmax(values):
    low = float(values.min())
    high = float(values.max())
    return (values - low) / (high - low + 1e-8)


class Retriever:
    def __init__(self, embedder=None):
        self.embedder = embedder or PLIPEmbedder()

        self.image_db = VectorDatabase.load(
            config.DB_DIR / "image_db.pkl"
        )

        self.text_db = VectorDatabase.load(
            config.DB_DIR / "text_db.pkl"
        )

        qa_path = config.DB_DIR / "qa_db.pkl"
        self.qa_db = (
            VectorDatabase.load(qa_path)
            if qa_path.exists()
            else None
        )

        if len(self.image_db) != len(self.text_db):
            raise ValueError(
                "image_db and text_db must have the same size"
            )

        self.image_index_by_id = {
            meta["image_id"]: i
            for i, meta in enumerate(
                self.image_db.metadata
            )
        }

        if self.qa_db is not None:
            self.qa_image_indices = np.array([
                self.image_index_by_id[
                    meta["image_id"]
                ]
                for meta in self.qa_db.metadata
            ], dtype=np.int32)
        else:
            self.qa_image_indices = None

        print(
            f"Retriever ready: "
            f"{len(self.image_db)} images, "
            f"{len(self.qa_db) if self.qa_db is not None else 0} QA chunks."
        )


    def _top_qa_per_image(
        self,
        question_embedding,
        top_n=2
    ):
        if self.qa_db is None:
            raise FileNotFoundError(
                "qa_db.pkl is missing. Run python src/build_index.py first."
            )

        qa_scores = (
            self.qa_db.vectors
            @ question_embedding
        )

        n_images = len(
            self.image_db
        )

        top_scores = np.full(
            (n_images, top_n),
            -1.0,
            dtype=np.float32
        )

        top_indices = np.full(
            (n_images, top_n),
            -1,
            dtype=np.int32
        )

        for qa_index, score in enumerate(
            qa_scores
        ):
            image_index = (
                self.qa_image_indices[
                    qa_index
                ]
            )

            min_position = int(
                np.argmin(
                    top_scores[
                        image_index
                    ]
                )
            )

            if (
                score
                > top_scores[
                    image_index,
                    min_position
                ]
            ):
                top_scores[
                    image_index,
                    min_position
                ] = score

                top_indices[
                    image_index,
                    min_position
                ] = qa_index

        order = np.argsort(
            -top_scores,
            axis=1
        )

        top_scores = np.take_along_axis(
            top_scores,
            order,
            axis=1
        )

        top_indices = np.take_along_axis(
            top_indices,
            order,
            axis=1
        )

        return (
            top_scores[:, 0],
            top_indices,
            top_scores
        )


    def retrieve(
        self,
        image,
        question=None,
        k=1,
        alpha=0.7,
        gate_threshold=-1.0,
        fusion="qa_score",
        candidate_k=config.CANDIDATE_K,
        qa_top_n=2
    ):
        image_embedding = (
            self.embedder.encode_image(
                image
            )
        )

        visual_scores = (
            self.image_db.vectors
            @ image_embedding
        )

        semantic_scores = None
        best_qa_indices = None
        best_qa_scores = None
        internal_ranked = None

        if (
            not question
            or fusion == "image"
        ):
            combined_scores = (
                visual_scores
            )

            internal_ranked = np.argsort(
                -combined_scores
            )

        elif fusion == "vector":
            question_embedding = (
                self.embedder.encode_text(
                    question
                )
            )

            fused = (
                alpha
                * image_embedding
                + (1.0 - alpha)
                * question_embedding
            )

            fused = (
                fused
                / max(
                    np.linalg.norm(
                        fused
                    ),
                    1e-8
                )
            )

            combined_scores = (
                self.image_db.vectors
                @ fused
            )

            internal_ranked = np.argsort(
                -combined_scores
            )

        elif fusion == "score":
            question_embedding = (
                self.embedder.encode_text(
                    question
                )
            )

            semantic_scores = (
                self.text_db.vectors
                @ question_embedding
            )

            visual_normalized = (
                _minmax(
                    visual_scores
                )
            )

            semantic_normalized = (
                _minmax(
                    semantic_scores
                )
            )

            combined_scores = (
                alpha
                * visual_normalized
                + (1.0 - alpha)
                * semantic_normalized
            )

            internal_ranked = np.argsort(
                -combined_scores
            )

        elif fusion == "qa_score":
            question_embedding = (
                self.embedder.encode_text(
                    question
                )
            )

            (
                semantic_scores,
                best_qa_indices,
                best_qa_scores
            ) = self._top_qa_per_image(
                question_embedding,
                top_n=qa_top_n
            )

            visual_normalized = (
                _minmax(
                    visual_scores
                )
            )

            semantic_normalized = (
                _minmax(
                    semantic_scores
                )
            )

            combined_scores = (
                alpha
                * visual_normalized
                + (1.0 - alpha)
                * semantic_normalized
            )

            pool_size = min(
                int(candidate_k),
                len(self.image_db)
            )

            visual_pool = np.argsort(
                -visual_normalized
            )[:pool_size]

            semantic_pool = np.argsort(
                -semantic_normalized
            )[:pool_size]

            candidate_pool = np.unique(
                np.concatenate([
                    visual_pool,
                    semantic_pool
                ])
            )

            internal_ranked = (
                candidate_pool[
                    np.argsort(
                        -combined_scores[
                            candidate_pool
                        ]
                    )
                ]
            )

        else:
            raise ValueError(
                f"Unknown fusion type: "
                f"{fusion}"
            )

        if len(internal_ranked) >= 2:
            top1_index = int(
                internal_ranked[0]
            )

            top2_index = int(
                internal_ranked[1]
            )

            combined_margin = float(
                combined_scores[
                    top1_index
                ]
                - combined_scores[
                    top2_index
                ]
            )
        else:
            combined_margin = 0.0

        order = (
            internal_ranked[:k]
        )

        candidates = []

        for index in order:
            metadata = (
                self.image_db.metadata[
                    index
                ]
            )

            candidate = {
                "image_id":
                    metadata["image_id"],

                "image_path":
                    metadata["image_path"],

                "description":
                    metadata["description"],

                "qa_pairs":
                    metadata["qa_pairs"],

                "similarity":
                    float(
                        visual_scores[
                            index
                        ]
                    ),

                "semantic_score":
                    (
                        float(
                            semantic_scores[
                                index
                            ]
                        )
                        if semantic_scores
                        is not None
                        else None
                    ),

                "combined_score":
                    float(
                        combined_scores[
                            index
                        ]
                    )
            }

            if (
                best_qa_indices
                is not None
            ):
                evidence = []

                for rank in range(
                    best_qa_indices.shape[1]
                ):
                    qa_index = int(
                        best_qa_indices[
                            index,
                            rank
                        ]
                    )

                    if qa_index < 0:
                        continue

                    qa_meta = (
                        self.qa_db.metadata[
                            qa_index
                        ]
                    )

                    evidence.append({
                        "question":
                            qa_meta[
                                "question"
                            ],

                        "answer":
                            qa_meta[
                                "answer"
                            ],

                        "score":
                            float(
                                best_qa_scores[
                                    index,
                                    rank
                                ]
                            )
                    })

                candidate[
                    "qa_evidence"
                ] = evidence

                if evidence:
                    candidate[
                        "best_qa_question"
                    ] = evidence[0][
                        "question"
                    ]

                    candidate[
                        "best_qa_answer"
                    ] = evidence[0][
                        "answer"
                    ]
                else:
                    candidate[
                        "best_qa_question"
                    ] = None

                    candidate[
                        "best_qa_answer"
                    ] = None

            candidates.append(
                candidate
            )

        top = candidates[0]

        confident = (
            top["similarity"]
            >= gate_threshold
        )

        return {
            "confident":
                confident,

            "top1_similarity":
                top["similarity"],

            "top1_semantic":
                top[
                    "semantic_score"
                ],

            "top1_combined":
                top[
                    "combined_score"
                ],

            "combined_margin":
                combined_margin,

            "candidates":
                candidates
        }
