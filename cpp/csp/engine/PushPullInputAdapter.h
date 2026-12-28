#ifndef _IN_CSP_ENGINE_PUSHPULLINPUTADAPTER_H
#define _IN_CSP_ENGINE_PUSHPULLINPUTADAPTER_H

#include <csp/engine/PushInputAdapter.h>
#include <csp/engine/PushPullEvent.h>
#include <csp/engine/PushPullStream.h>

namespace csp
{

//A variation of PushInputAdapter that lets you schedule historical data as well.  Used for adapters
//that can replay history and switch to realtime seamlessly ( ie kafka )
//Adapters can optionally be fed replay data through a bounded PushPullStream, see PushPullStream.h
//Note that a producer thread feeding multiple streams must never block on any single stream, since the engine may be
//waiting on another stream fed by that same thread.  Use a non-blocking stream and stop reading from the source while full()
class PushPullInputAdapter : public PushInputAdapter
{
public:
    PushPullInputAdapter( Engine * engine, CspTypePtr & type, PushMode pushMode,
                          PushGroup * group = nullptr, bool adjustOutOfOrderTime = false );
    ~PushPullInputAdapter();
    
    template<typename T>
    void pushTick( bool live, DateTime time, T &&value, PushBatch *batch = nullptr );

    void flagReplayComplete();

    //Opt in to getting replay data through a PushPullStream rather than the engine's shared replay queue, must be called before start.
    //stream can be left null if it isnt known yet and bound later with setStream from the producer thread before the first replay tick
    void useStream( PushPullStream * stream = nullptr );
    void setStream( PushPullStream * stream ) { m_stream = stream; }
    PushPullStream * stream() const           { return m_stream; }

    void start( DateTime start, DateTime end ) override;
    void stop() override;

protected:

    virtual PushPullEvent * nextPullEvent();

    bool flaggedLive() const { return m_notifiedEndOfPull; }

    void setNextPushPullEvent( PushPullEvent * event )
    {
        if( !m_nextPullEvent )
            m_nextPullEvent = event;
        else
        {
            assert( m_tailEvent );
            assert( m_nextPullEvent );
            m_tailEvent -> next = event;
        }

        m_tailEvent = event;
        event -> next = nullptr;
    }
    
private:
    friend class PushPullStream;

    bool processNextPullEvent( PushPullEvent *& nextEvent );
    void scheduleNextPullEvent( PushPullEvent * nextEvent );

    //consumes and deletes the event, returns false if it couldnt be consumed this cycle
    bool consumePullEvent( PushPullEvent * event );
    void deletePullEvent( PushPullEvent * event );

    PushPullStream  * m_stream;
    Scheduler::Handle m_timerHandle;
    PushPullEvent   * m_nextPullEvent;
    PushPullEvent   * m_tailEvent;
    bool              m_notifiedEndOfPull; //flagged when we're done pushing pull values
    bool              m_adjustOutOfOrderTime;
    bool              m_useStream;
};

inline void PushPullInputAdapter::flagReplayComplete()
{
    if( !m_notifiedEndOfPull ) [[unlikely]]
    {
        m_notifiedEndOfPull = true;
        //adapters fed by streams dont use the engine replay queue
        if( !m_useStream )
        {
            auto * replayCompleteEvent = new PushPullEvent( this, DateTime::NONE() );
            rootEngine() -> pushPullEventQueue().push( replayCompleteEvent );
        }
    }
}

template<typename T>
inline void PushPullInputAdapter::pushTick( bool live, DateTime time, T &&value, PushBatch *batch )
{
    static_assert( std::is_trivially_move_constructible<typename std::remove_reference<T>::type>::value ||
                   std::is_rvalue_reference<decltype( value )>::value, "Push tick value must be rvalue or native type" );

    if( live )
    {
        flagReplayComplete();
        PushInputAdapter::pushTick( std::forward<T>( value ), batch );
    }
    else
    {
        if( m_notifiedEndOfPull ) [[unlikely]]
            CSP_THROW( RuntimeException, "PushPullInputAdapter tried to push a sim tick after live tick" );

        if( m_useStream && !m_stream ) [[unlikely]]
            CSP_THROW( RuntimeException, "PushPullInputAdapter tried to push a sim tick before its PushPullStream was set" );

        PushPullEvent * event = new TypedPushPullEvent<T>( this, time, std::forward<T>(value) );
        if( m_useStream )
        {
            if( !m_stream -> push( event ) )
                delete static_cast<TypedPushPullEvent<T> *>( event );
        }
        else
            rootEngine() -> pushPullEventQueue().push( event );
    }
}

}

#endif
