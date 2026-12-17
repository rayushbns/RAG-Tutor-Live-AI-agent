import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import '../services/web_bridge.dart';

class SimpleMarkdownView extends StatelessWidget {
  final String markdown;

  const SimpleMarkdownView({super.key, required this.markdown});

  @override
  Widget build(BuildContext context) {
    final blocks = _parseBlocks(markdown);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: blocks.map((b) => _buildBlock(context, b)).toList(),
    );
  }

  List<_MdBlock> _parseBlocks(String raw) {
    final result = <_MdBlock>[];
    final codeRegex = RegExp(r'```(\w*)\n([\s\S]*?)```');
    int lastEnd = 0;

    for (final match in codeRegex.allMatches(raw)) {
      if (match.start > lastEnd) {
        _parseTextSegment(raw.substring(lastEnd, match.start), result);
      }
      result.add(_MdBlock.code(
        lang: (match.group(1) ?? 'python').trim(),
        text: (match.group(2) ?? '').trim(),
      ));
      lastEnd = match.end;
    }

    if (lastEnd < raw.length) {
      _parseTextSegment(raw.substring(lastEnd), result);
    }
    return result;
  }

  void _parseTextSegment(String text, List<_MdBlock> out) {
    for (final rawLine in text.split('\n')) {
      final line = rawLine.trim();
      if (line.isEmpty) continue;
      final headingMatch = RegExp(r'^#{1,4}\s+(.+)$').firstMatch(line);
      if (headingMatch != null) {
        out.add(_MdBlock.heading(headingMatch.group(1)!));
        continue;
      }
      final bulletMatch = RegExp(r'^[-*•]\s+(.+)$').firstMatch(line);
      if (bulletMatch != null) {
        out.add(_MdBlock.bullet(bulletMatch.group(1)!));
        continue;
      }
      out.add(_MdBlock.paragraph(line));
    }
  }

  Widget _buildBlock(BuildContext context, _MdBlock block) {
    switch (block.kind) {
      case _BlockKind.heading:
        return Padding(
          padding: const EdgeInsets.only(top: 6, bottom: 6),
          child: Text(
            block.text,
            style: const TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w700,
              color: Color(0xFFE0F2FE),
            ),
          ),
        );
      case _BlockKind.bullet:
        return Padding(
          padding: const EdgeInsets.only(left: 8, bottom: 5),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                '•  ',
                style: TextStyle(color: Color(0xFF38BDF8), fontSize: 14),
              ),
              Expanded(child: _buildRichText(block.text)),
            ],
          ),
        );
      case _BlockKind.code:
        return Container(
          width: double.infinity,
          margin: const EdgeInsets.symmetric(vertical: 8),
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: const Color(0xFF020617),
            borderRadius: BorderRadius.circular(10),
            border: Border.all(color: const Color(0x3894A3B8)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(
                    block.lang.isEmpty ? 'code' : block.lang,
                    style: const TextStyle(
                      fontSize: 11,
                      color: Color(0xFF94A3B8),
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  InkWell(
                    onTap: () {
                      Clipboard.setData(ClipboardData(text: block.text));
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('Code copied to clipboard'),
                          duration: Duration(seconds: 1),
                        ),
                      );
                    },
                    child: const Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(Icons.copy_rounded, size: 13, color: Color(0xFF38BDF8)),
                        SizedBox(width: 4),
                        Text(
                          'Copy',
                          style: TextStyle(fontSize: 11, color: Color(0xFF38BDF8)),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: SelectableText(
                  block.text,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12.5,
                    height: 1.45,
                    color: Color(0xFFE2E8F0),
                  ),
                ),
              ),
            ],
          ),
        );
      case _BlockKind.paragraph:
        return Padding(
          padding: const EdgeInsets.only(bottom: 8),
          child: _buildRichText(block.text),
        );
    }
  }

  Widget _buildRichText(String text) {
    final spans = <InlineSpan>[];
    final tokenRegex = RegExp(
      r'(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^)]+\)|\*[^*]+\*)',
    );
    int idx = 0;

    for (final m in tokenRegex.allMatches(text)) {
      if (m.start > idx) {
        spans.add(TextSpan(text: text.substring(idx, m.start)));
      }
      final tok = m.group(0)!;
      if (tok.startsWith('**') && tok.endsWith('**')) {
        spans.add(TextSpan(
          text: tok.substring(2, tok.length - 2),
          style: const TextStyle(fontWeight: FontWeight.w700, color: Colors.white),
        ));
      } else if (tok.startsWith('*') && tok.endsWith('*')) {
        spans.add(TextSpan(
          text: tok.substring(1, tok.length - 1),
          style: const TextStyle(
            fontStyle: FontStyle.italic,
            color: Color(0xFFCBD5E1),
          ),
        ));
      } else if (tok.startsWith('`') && tok.endsWith('`')) {
        spans.add(TextSpan(
          text: ' ${tok.substring(1, tok.length - 1)} ',
          style: const TextStyle(
            fontFamily: 'monospace',
            fontSize: 12.5,
            color: Color(0xFF7DD3FC),
            backgroundColor: Color(0x2238BDF8),
          ),
        ));
      } else if (tok.startsWith('[')) {
        final lm = RegExp(r'^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$').firstMatch(tok);
        if (lm != null) {
          final label = lm.group(1)!;
          final url = lm.group(2)!;
          spans.add(TextSpan(
            text: label,
            style: const TextStyle(
              color: Color(0xFF38BDF8),
              decoration: TextDecoration.underline,
            ),
            recognizer: TapGestureRecognizer()..onTap = () => WebBridge.openUrl(url),
          ));
        } else {
          spans.add(TextSpan(text: tok));
        }
      }
      idx = m.end;
    }

    if (idx < text.length) {
      spans.add(TextSpan(text: text.substring(idx)));
    }

    return SelectableText.rich(
      TextSpan(
        style: const TextStyle(
          fontSize: 14,
          height: 1.52,
          color: Color(0xFFE2E8F0),
        ),
        children: spans,
      ),
    );
  }
}

enum _BlockKind { heading, paragraph, bullet, code }

class _MdBlock {
  final _BlockKind kind;
  final String text;
  final String lang;

  const _MdBlock(this.kind, this.text, [this.lang = '']);

  factory _MdBlock.heading(String t) => _MdBlock(_BlockKind.heading, t);
  factory _MdBlock.paragraph(String t) => _MdBlock(_BlockKind.paragraph, t);
  factory _MdBlock.bullet(String t) => _MdBlock(_BlockKind.bullet, t);
  factory _MdBlock.code({required String lang, required String text}) =>
      _MdBlock(_BlockKind.code, text, lang);
}
