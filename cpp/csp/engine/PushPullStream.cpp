#include <csp/engine/PushPullStream.h>
#include <csp/engine/PushPullInputAdapter.h>

namespace csp
{

PushPullStream::PushPullStream( RootEngine * engine, size_t capacity, bool blocking ) : m_engine( engine ),
                                                                                       m_nextEvent( nullptr ),
                                                                                       m_capacity( capacity ),
                                                                                       m_blocking( blocking ),
                                                                                       m_size( 0 ),
                                                                                       m_replayComplete( false ),
                                                                                       m_stopped( false )
{
    if( capacity == 0 )
        CSP_THROW( ValueError, "PushPullStream capacity must be greater than 0" );
}

PushPullStream::~PushPullStream()
{
}

bool PushPullStream::push( PushPullEvent * event )
{
    if( m_blocking && full() )
        waitWhileFull();

    if( m_stopped )
        return false;

    ++m_size;
    m_queue.push( event );
    return true;
}

void PushPullStream::waitWhileFull()
{
    std::unique_lock<std::mutex> lock( m_lock );
    m_notFull.wait( lock, [ this ]() { return !full() || m_stopped; } );
}

void PushPullStream::start()
{
    m_nextEvent = nextEvent();
    if( m_nextEvent )
        scheduleNextEvent();
}

void PushPullStream::stop()
{
    if( m_stopped.exchange( true ) )
        return;

    //release any blocked producers, they will drop their events
    {
        std::lock_guard<std::mutex> guard( m_lock );
        m_notFull.notify_all();
    }

    m_engine -> cancelCallback( m_timerHandle );

    //free up any unused events
    if( m_nextEvent )
        m_nextEvent -> adapter -> deletePullEvent( m_nextEvent );

    while( auto * event = m_queue.pop() )
        event -> adapter -> deletePullEvent( event );
}

PushPullEvent * PushPullStream::nextEvent()
{
    //The engine cant make progress until it knows the time of the next event on the stream, so we wait until one arrives
    //or the stream is flagged replay complete.  Producers push all of their events before flagging complete, so we read the
    //flag *before* checking the queue: if it was already set and the queue is still empty, no more events are coming
    PushPullEvent * event;
    while( true )
    {
        bool complete = m_replayComplete;
        if( ( event = m_queue.peek() ) )
            break;
        if( complete )
            return nullptr;
    }

    m_queue.pop();

    //Always force time before start to start, see PushPullInputAdapter::nextPullEvent
    if( event -> time < m_engine -> startTime() ) [[unlikely]]
        event -> time = m_engine -> startTime();

    //out of order times are only allowed if the adapter opted in, otherwise scheduling in the past will throw
    if( event -> adapter -> m_adjustOutOfOrderTime )
        event -> time = std::max( event -> time, m_engine -> now() );
    return event;
}

void PushPullStream::scheduleNextEvent()
{
    m_timerHandle = m_engine -> scheduleCallback( m_nextEvent -> time, [ this ]() { return processNextEvent(); } );
}

const InputAdapter * PushPullStream::processNextEvent()
{
    //Consume all events at the current time.  If an adapter cant consume its tick this cycle ( ie NON_COLLAPSING ) we return it
    //so the scheduler defers us to the next cycle, holding on to m_nextEvent to re-attempt
    do
    {
        if( !m_nextEvent -> adapter -> consumePullEvent( m_nextEvent ) )
            return m_nextEvent -> adapter;

        eventConsumed();
        m_nextEvent = nextEvent();
    } while( m_nextEvent && m_nextEvent -> time == m_engine -> now() );

    if( m_nextEvent )
        scheduleNextEvent();

    return nullptr;
}

void PushPullStream::eventConsumed()
{
    //wake blocked producers when we drop below capacity
    if( m_size-- >= m_capacity && m_blocking ) [[unlikely]]
    {
        std::lock_guard<std::mutex> guard( m_lock );
        m_notFull.notify_all();
    }
}

}
