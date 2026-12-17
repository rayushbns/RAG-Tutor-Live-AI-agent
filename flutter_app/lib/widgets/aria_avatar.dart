import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:livekit_client/livekit_client.dart';

enum AvatarMood { idle, searching, speaking }

class AriaAvatarWidget extends StatefulWidget {
  final AvatarMood mood;
  final int viseme;
  final VideoTrack? livekitVideoTrack;
  final bool livekitConnected;
  final bool livekitConnecting;
  final String avatarProvider;
  final String roomStatusDetail;

  const AriaAvatarWidget({
    super.key,
    required this.mood,
    required this.viseme,
    this.livekitVideoTrack,
    this.livekitConnected = false,
    this.livekitConnecting = false,
    this.avatarProvider = 'tavus',
    this.roomStatusDetail = '',
  });

  @override
  State<AriaAvatarWidget> createState() => _AriaAvatarWidgetState();
}

class _AriaAvatarWidgetState extends State<AriaAvatarWidget>
    with TickerProviderStateMixin {
  late final AnimationController _pulseCtrl;
  late final AnimationController _breatheCtrl;

  @override
  void initState() {
    super.initState();
    _pulseCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1100),
    )..repeat(reverse: true);

    _breatheCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 3400),
    )..repeat(reverse: true);
  }

  @override
  void dispose() {
    _pulseCtrl.dispose();
    _breatheCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isSpeaking = widget.mood == AvatarMood.speaking;
    final hasLiveVideo = widget.livekitVideoTrack != null;

    if (hasLiveVideo) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Container(
            height: 250,
            width: double.infinity,
            decoration: BoxDecoration(
              color: const Color(0xFF020617),
              border: Border.all(width: 1.6, color: const Color(0xAA22C55E)),
            ),
            child: VideoTrackRenderer(
              widget.livekitVideoTrack!,
              key: ValueKey(widget.livekitVideoTrack!.sid ?? 'lk_video'),
              fit: VideoViewFit.cover,
            ),
          ),
          const SizedBox(height: 6),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
            decoration: BoxDecoration(
              color: const Color(0xCC14532D),
              borderRadius: BorderRadius.circular(8),
              border: Border.all(color: const Color(0x6622C55E)),
            ),
            child: Row(
              children: [
                Container(
                  width: 7,
                  height: 7,
                  decoration: const BoxDecoration(
                    shape: BoxShape.circle,
                    color: Color(0xFF22C55E),
                  ),
                ),
                const SizedBox(width: 7),
                Expanded(
                  child: Text(
                    'LIVEKIT · ${widget.avatarProvider.toUpperCase()} VIDEO'
                    '${widget.roomStatusDetail.isNotEmpty ? ' · ${widget.roomStatusDetail}' : ''}',
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontSize: 10.5,
                      fontWeight: FontWeight.w700,
                      color: Colors.white,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      );
    }

    return Container(
      height: 270,
      width: double.infinity,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(16),
        border: Border.all(
          width: isSpeaking ? 1.6 : 1.1,
          color: isSpeaking ? const Color(0xAA38BDF8) : const Color(0x3838BDF8),
        ),
        color: const Color(0xFF0B1120),
        boxShadow: isSpeaking
            ? const [
                BoxShadow(
                  color: Color(0x3338BDF8),
                  blurRadius: 20,
                  spreadRadius: 1,
                ),
              ]
            : null,
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(15),
        child: Stack(
          fit: StackFit.expand,
          children: [
            AnimatedBuilder(
              animation: Listenable.merge([_breatheCtrl, _pulseCtrl]),
              builder: (context, child) {
                final scale = isSpeaking
                    ? 1.02 + (_pulseCtrl.value * 0.015)
                    : 1.0 + (_breatheCtrl.value * 0.014);
                return Transform.scale(
                  scale: scale,
                  child: child,
                );
              },
              child: Image.asset(
                'assets/images/aria_portrait.jpg',
                fit: BoxFit.cover,
                alignment: const Alignment(0, -0.25),
              ),
            ),

            // Subtle bottom gradient vignette for legibility
            const Positioned.fill(
              child: IgnorePointer(
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      stops: [0.55, 1.0],
                      colors: [
                        Colors.transparent,
                        Color(0xCC020617),
                      ],
                    ),
                  ),
                ),
              ),
            ),

            // Top-left studio badge
            Positioned(
              top: 10,
              left: 10,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                decoration: BoxDecoration(
                  color: const Color(0xB30F172A),
                  borderRadius: BorderRadius.circular(999),
                  border: Border.all(color: const Color(0x4494A3B8)),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Container(
                      width: 7,
                      height: 7,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: widget.livekitConnecting
                            ? const Color(0xFFF59E0B)
                            : const Color(0xFF38BDF8),
                      ),
                    ),
                    const SizedBox(width: 6),
                    Text(
                      widget.livekitConnecting
                          ? 'JOINING LIVEKIT ROOM...'
                          : 'DEV · REALISTIC STUDIO',
                      style: const TextStyle(
                        fontSize: 10.5,
                        fontWeight: FontWeight.w700,
                        letterSpacing: 0.5,
                        color: Colors.white,
                      ),
                    ),
                  ],
                ),
              ),
            ),

            // Waiting overlay when connected to room before avatar track arrives
            if (widget.livekitConnected)
              Positioned(
                top: 10,
                right: 10,
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                  decoration: BoxDecoration(
                    color: const Color(0xCC78350F),
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const SizedBox(
                        width: 10,
                        height: 10,
                        child: CircularProgressIndicator(
                          strokeWidth: 1.6,
                          color: Color(0xFFFDE68A),
                        ),
                      ),
                      const SizedBox(width: 6),
                      Text(
                        widget.roomStatusDetail.isNotEmpty
                            ? widget.roomStatusDetail
                            : 'Waiting for Avatar Video',
                        style: const TextStyle(fontSize: 10.5, color: Color(0xFFFDE68A)),
                      ),
                    ],
                  ),
                ),
              ),

            // Bottom audio equalizer visualizer
            Positioned(
              bottom: 10,
              left: 0,
              right: 0,
              child: Center(
                child: AnimatedBuilder(
                  animation: _pulseCtrl,
                  builder: (context, _) {
                    return Opacity(
                      opacity: isSpeaking ? 1.0 : 0.35,
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.end,
                        children: List.generate(9, (i) {
                          final phase = (_pulseCtrl.value * math.pi * 2) + i * 0.75;
                          final vBoost = widget.viseme == 0 ? 0.6 : 1.0;
                          final h = isSpeaking
                              ? (6.0 + math.sin(phase).abs() * 15.0) * vBoost
                              : 4.5;
                          return Container(
                            width: 3.5,
                            height: h,
                            margin: const EdgeInsets.symmetric(horizontal: 2),
                            decoration: BoxDecoration(
                              borderRadius: BorderRadius.circular(3),
                              gradient: const LinearGradient(
                                begin: Alignment.topCenter,
                                end: Alignment.bottomCenter,
                                colors: [Color(0xFF38BDF8), Color(0xFFA855F7)],
                              ),
                            ),
                          );
                        }),
                      ),
                    );
                  },
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
