import 'package:flutter/material.dart';
import '../services/rag_api.dart';
import '../services/web_bridge.dart';

class RagPipelineStepper extends StatelessWidget {
  final int activeStep; // -1 idle, 0..4 active, 5 all done
  final String timingLabel;

  const RagPipelineStepper({
    super.key,
    required this.activeStep,
    required this.timingLabel,
  });

  static const _steps = ['Query', 'Embed', 'ChromaDB', 'Ground', 'Avatar'];

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(11),
      decoration: BoxDecoration(
        color: const Color(0xAA0F172A),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: const Color(0x2894A3B8)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              const Text(
                'LIVE RAG PIPELINE',
                style: TextStyle(
                  fontSize: 10.5,
                  fontWeight: FontWeight.w700,
                  letterSpacing: 0.9,
                  color: Color(0xFF94A3B8),
                ),
              ),
              Text(
                timingLabel,
                style: const TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                  color: Color(0xFF38BDF8),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 4,
            runSpacing: 4,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: List.generate(_steps.length * 2 - 1, (i) {
              if (i.isOdd) {
                return const Text(
                  '→',
                  style: TextStyle(color: Color(0xFF475569), fontSize: 11),
                );
              }
              final idx = i ~/ 2;
              final isDone = activeStep == 5 || (activeStep >= 0 && idx < activeStep);
              final isActive = activeStep == idx;
              return Container(
                padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 4),
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(7),
                  color: isActive
                      ? const Color(0x3338BDF8)
                      : isDone
                          ? const Color(0x2222C55E)
                          : const Color(0xCC1E293B),
                  border: Border.all(
                    color: isActive
                        ? const Color(0xFF38BDF8)
                        : isDone
                            ? const Color(0x6622C55E)
                            : const Color(0x2894A3B8),
                  ),
                ),
                child: Text(
                  _steps[idx],
                  style: TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w600,
                    color: isActive
                        ? const Color(0xFFE0F2FE)
                        : isDone
                            ? const Color(0xFFBBF7D0)
                            : const Color(0xFF94A3B8),
                  ),
                ),
              );
            }),
          ),
        ],
      ),
    );
  }
}

class SourcesGrid extends StatelessWidget {
  final List<SourceChunk> sources;
  final bool initiallyExpanded;

  const SourcesGrid({
    super.key,
    required this.sources,
    this.initiallyExpanded = false,
  });

  @override
  Widget build(BuildContext context) {
    if (sources.isEmpty) return const SizedBox.shrink();

    return Theme(
      data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
      child: ExpansionTile(
        initiallyExpanded: initiallyExpanded,
        tilePadding: EdgeInsets.zero,
        childrenPadding: const EdgeInsets.only(top: 6),
        title: Text(
          'Retrieved LangChain Sources (${sources.length} chunks)',
          style: const TextStyle(
            fontSize: 12.5,
            fontWeight: FontWeight.w600,
            color: Color(0xFF94A3B8),
          ),
        ),
        children: [
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: sources.map((s) {
              final pct = (s.similarity * 100).round();
              return Container(
                width: 260,
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: const Color(0xAA020617),
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(color: const Color(0x2894A3B8)),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(
                          child: InkWell(
                            onTap: () => WebBridge.openUrl(s.htmlUrl),
                            child: Text(
                              '${s.title} · ${s.section}',
                              maxLines: 2,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(
                                fontSize: 11.5,
                                fontWeight: FontWeight.w600,
                                color: Color(0xFF7DD3FC),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(width: 6),
                        Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 6,
                            vertical: 2,
                          ),
                          decoration: BoxDecoration(
                            color: const Color(0x2422C55E),
                            borderRadius: BorderRadius.circular(6),
                          ),
                          child: Text(
                            '$pct% match',
                            style: const TextStyle(
                              fontSize: 10.5,
                              color: Color(0xFF86EFAC),
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 5),
                    Text(
                      s.text,
                      maxLines: 3,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontSize: 11,
                        height: 1.38,
                        color: Color(0xFF94A3B8),
                      ),
                    ),
                  ],
                ),
              );
            }).toList(),
          ),
        ],
      ),
    );
  }
}
